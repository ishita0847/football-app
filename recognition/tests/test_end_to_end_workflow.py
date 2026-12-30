"""Stage 4C end-to-end integration tests: Enrollment -> Gallery -> Group Recognition -> Referee Review -> Attendance."""

from pathlib import Path
import json
import sys
import unittest
import numpy as np

ROOT = Path(__file__).resolve().parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from recognition import (  # noqa: E402
    GROUP_STATUS_INVALID_IMAGE,
    GROUP_STATUS_NOT_DETECTED,
    GROUP_STATUS_PROCESSED,
    REC_STATUS_UNRECOGNIZED,
    REC_STATUS_UNSURE,
    REC_STATUS_VERIFIED_CANDIDATE,
    REVIEW_STATE_AI_ACCEPTED,
    REVIEW_STATE_MANUALLY_ASSIGNED,
    REVIEW_STATE_MARKED_UNUSABLE,
    REVIEW_STATE_NEEDS_CLARIFICATION,
    REVIEW_STATE_PENDING,
    STATUS_ENROLLMENT_READY,
    AttendanceRecognitionOrchestrator,
    DuplicateAttendanceConflictError,
    EnrolledPlayerRecord,
    GroupMatchingConfig,
    GroupRecognitionConfig,
    GroupRecognitionPipeline,
    InvalidStateTransitionError,
    PlayerEnrollmentPipeline,
    ReviewContractError,
    RosterEligibilityError,
    RosterPlayer,
)

SELECTED_DIR = ROOT / "datasets" / "annotations" / "revised_tight_face" / "selected_images"
PORTRAIT_1 = SELECTED_DIR / "55_Sports_Coach_Trainer_sportcoaching_55_69.jpg"
PORTRAIT_2 = SELECTED_DIR / "55_Sports_Coach_Trainer_sportcoaching_55_527.jpg"
FOOTBALL_GROUP_1 = ROOT / "datasets" / "sample" / "36_Football_Football_36_106.jpg"


def _yunet_row(x: float, y: float, w: float, h: float, conf: float = 0.96) -> np.ndarray:
    r = np.zeros((15,), dtype=np.float32)
    r[0], r[1], r[2], r[3], r[14] = x, y, w, h, conf
    r[4], r[5] = x + 0.30 * w, y + 0.38 * h
    r[6], r[7] = x + 0.70 * w, y + 0.38 * h
    r[8], r[9] = x + 0.50 * w, y + 0.55 * h
    r[10], r[11] = x + 0.34 * w, y + 0.76 * h
    r[12], r[13] = x + 0.66 * w, y + 0.76 * h
    return r


def _sharp_canvas(w: int = 640, h: int = 360) -> np.ndarray:
    rng = np.random.default_rng(123)
    noise = rng.integers(-40, 41, size=(h, w, 3), dtype=np.int16)
    im = np.clip(128 + noise, 0, 255).astype(np.uint8)
    im[::2, ::2] = 185
    return im


def _unit_vec(weights: dict[int, float]) -> np.ndarray:
    v = np.zeros((128,), dtype=np.float32)
    for idx, val in weights.items():
        v[idx] = val
    return (v / np.linalg.norm(v)).astype(np.float32)


class _DetMock:
    def __init__(self, rows: np.ndarray | None) -> None:
        self._rows = rows

    def setInputSize(self, sz) -> None:
        pass

    def detect(self, im):
        return (0 if self._rows is None else len(self._rows)), self._rows


class _RecMock:
    def __init__(self, x_map: dict[int, np.ndarray], fail_xs: set[int] | None = None) -> None:
        self._x_map = x_map
        self._fail_xs = fail_xs or set()

    def alignCrop(self, im, face_row):
        fx = int(round(float(face_row[0])))
        if fx in self._fail_xs:
            return np.zeros((24, 24, 3), dtype=np.uint8)
        crop = np.full((112, 112, 3), 120, dtype=np.uint8)
        crop[0, 0, 0] = fx % 256
        crop[0, 0, 1] = fx // 256
        return crop

    def feature(self, aligned):
        fx = int(aligned[0, 0, 0]) + 256 * int(aligned[0, 0, 1])
        return self._x_map.get(fx, np.zeros((128,), dtype=np.float32))


class TestStage4CEndToEndWorkflow(unittest.TestCase):
    def _build_synthetic_orchestrator(
        self,
        *,
        group_rows: np.ndarray | None,
        group_vec_by_x: dict[int, np.ndarray],
        enroll_vec: np.ndarray | None = None,
        fail_align_xs: set[int] | None = None,
        verify_threshold: float | None = 0.80,
        ambiguity_margin: float = 0.05,
    ) -> AttendanceRecognitionOrchestrator:
        enroll_pipe = PlayerEnrollmentPipeline(
            detector=_DetMock(np.array([_yunet_row(80, 60, 140, 180, 0.96)])),
            recognizer=_RecMock({80: enroll_vec if enroll_vec is not None else _unit_vec({0: 1.0})}),
        )
        group_cfg = GroupRecognitionConfig(
            matching=GroupMatchingConfig(
                experimental_verification_threshold=verify_threshold,
                experimental_ambiguity_margin=ambiguity_margin,
            )
        )
        group_pipe = GroupRecognitionPipeline(
            config=group_cfg,
            detector=_DetMock(group_rows),
            recognizer=_RecMock(group_vec_by_x, fail_xs=fail_align_xs),
        )
        return AttendanceRecognitionOrchestrator(
            enrollment_pipeline=enroll_pipe,
            group_pipeline=group_pipe,
        )

    def test_scenario_01_real_onnx_enrollment_gallery_recognition_and_session(self) -> None:
        if not PORTRAIT_1.exists() or not PORTRAIT_2.exists() or not FOOTBALL_GROUP_1.exists():
            self.skipTest("Missing sample image fixtures.")

        orch = AttendanceRecognitionOrchestrator()
        e1 = orch.enroll_player(PORTRAIT_1)
        e2 = orch.enroll_player(PORTRAIT_2)
        self.assertEqual(e1.status, STATUS_ENROLLMENT_READY)
        self.assertEqual(e2.status, STATUS_ENROLLMENT_READY)

        rec1, ros1 = orch.build_enrolled_player_from_result(
            e1, player_id="syn_real_1", display_name="Coach Sample 1", team_id="team_a", age_group_id="U14"
        )
        rec2, ros2 = orch.build_enrolled_player_from_result(
            e2, player_id="syn_real_2", display_name="Coach Sample 2", team_id="team_a", age_group_id="U14"
        )
        gallery, roster = orch.build_team_gallery(
            [rec1, rec2], team_id="team_a", age_group_id="U14"
        )
        self.assertEqual(gallery.player_count, 2)
        self.assertEqual(len(roster), 2)

        rec_res, session = orch.start_attendance_review_from_photo(
            FOOTBALL_GROUP_1,
            gallery=gallery,
            eligible_roster=roster,
            tournament_id="tourn_e2e",
            match_id="match_01",
            team_id="team_a",
            age_group_id="U14",
            photo_ref="media://tourn_e2e/match_01/photo",
            session_id="sess_e2e_01",
        )
        self.assertEqual(rec_res.status, GROUP_STATUS_PROCESSED)
        self.assertGreater(len(session.faces), 1)
        self.assertEqual(session.get_confirmed_attendance_records(), [])
        summary = orch.get_attendance_summary(session)
        self.assertEqual(summary.confirmed_attendance_count, 0)
        self.assertFalse(summary.ready_for_final_submission)

    def test_scenario_02_03_confirm_and_correct_ai_suggestion_preserving_audit_and_immutability(self) -> None:
        v_p1 = _unit_vec({0: 1.0})
        v_p2 = _unit_vec({1: 1.0})
        v_p3 = _unit_vec({2: 1.0})

        orch = self._build_synthetic_orchestrator(
            group_rows=np.array([
                _yunet_row(50, 60, 120, 150, 0.97),
                _yunet_row(250, 60, 120, 150, 0.95),
            ]),
            group_vec_by_x={50: v_p1, 250: v_p2},
            enroll_vec=v_p1,
        )
        # Enroll player 1 dynamically via Stage 3A pipeline + supply player 2 & 3 synthetic records
        enroll_res = orch.enroll_player(_sharp_canvas(320, 320))
        rec1, ros1 = orch.build_enrolled_player_from_result(
            enroll_res, player_id="syn_p1", display_name="Player One", team_id="tm1", age_group_id="U14", jersey_number="7"
        )
        rec2 = EnrolledPlayerRecord("syn_p2", v_p2, "Player Two", {"team_id": "tm1", "age_group_id": "U14"})
        rec3 = EnrolledPlayerRecord("syn_p3", v_p3, "Player Three", {"team_id": "tm1", "age_group_id": "U14"})
        ros2 = RosterPlayer("syn_p2", "Player Two", "tm1", "U14", "9", True)
        ros3 = RosterPlayer("syn_p3", "Player Three", "tm1", "U14", "11", True)

        gal, roster = orch.build_team_gallery(
            [rec1, rec2, rec3], team_id="tm1", age_group_id="U14", roster_players=[ros1, ros2, ros3]
        )
        _, session = orch.start_attendance_review_from_photo(
            _sharp_canvas(),
            gallery=gal,
            eligible_roster=roster,
            tournament_id="t1",
            match_id="m1",
            team_id="tm1",
            age_group_id="U14",
            photo_ref="media://t1/m1/p1",
            session_id="sess_02",
        )

        # Scenario 2: Confirm AI suggestion on face 0 -> exactly 1 attendance + audit event
        self.assertEqual(session.faces[0].review_state, REVIEW_STATE_PENDING)
        ev_confirm = orch.confirm_suggested_player(
            session, face_id="sess_02:face_000", referee_id="ref_10"
        )
        self.assertEqual(ev_confirm.new_player_id, "syn_p1")
        self.assertFalse(ev_confirm.is_correction)
        summary = orch.get_attendance_summary(session)
        self.assertEqual(summary.confirmed_attendance_count, 1)
        self.assertEqual(summary.audit_event_count, 1)

        # Scenario 3: Referee rejects/corrects face 1 AI suggestion (syn_p2) and assigns syn_p3 instead
        ev_rej = orch.reject_suggested_player(
            session, face_id="sess_02:face_001", referee_id="ref_10", comment="Jersey shows #11"
        )
        self.assertEqual(session.faces[1].review_state, REVIEW_STATE_NEEDS_CLARIFICATION)
        self.assertFalse(ev_rej.is_correction)

        ev_fix = orch.select_different_player(
            session,
            face_id="sess_02:face_001",
            referee_id="ref_10",
            selected_player_id="syn_p3",
            comment="Assigned jersey #11",
        )
        self.assertEqual(session.faces[1].review_state, REVIEW_STATE_MANUALLY_ASSIGNED)
        self.assertEqual(ev_fix.new_player_id, "syn_p3")
        # Original AI recognition fields remain preserved & distinguishable from human correction
        self.assertEqual(session.faces[1].suggested_player_id, "syn_p2")
        self.assertEqual(session.faces[1].confirmed_player_id, "syn_p3")
        self.assertEqual(session.faces[1].recognition_status, REC_STATUS_VERIFIED_CANDIDATE)

        final_sum = orch.get_attendance_summary(session)
        self.assertTrue(final_sum.ready_for_final_submission)
        self.assertEqual(final_sum.confirmed_attendance_count, 2)
        self.assertEqual(
            {r["player_id"] for r in final_sum.confirmed_attendance},
            {"syn_p1", "syn_p3"},
        )

    def test_scenario_04_ambiguous_or_uncalibrated_never_auto_confirms(self) -> None:
        v1 = _unit_vec({0: 1.0, 1: 0.60})
        v2 = _unit_vec({0: 1.0, 1: 0.56})
        # Test both uncalibrated threshold (None) and close ambiguous candidates
        for verify_thr in (None, 0.80):
            orch = self._build_synthetic_orchestrator(
                group_rows=np.array([_yunet_row(60, 60, 120, 150, 0.96)]),
                group_vec_by_x={60: _unit_vec({0: 0.85, 1: 0.50})},
                verify_threshold=verify_thr,
                ambiguity_margin=0.05,
            )
            gal, roster = orch.build_team_gallery(
                [
                    EnrolledPlayerRecord("syn_a", v1, "Player A", {"team_id": "tm1", "age_group_id": "U14"}),
                    EnrolledPlayerRecord("syn_b", v2, "Player B", {"team_id": "tm1", "age_group_id": "U14"}),
                ],
                team_id="tm1",
                age_group_id="U14",
            )
            rec_res, session = orch.start_attendance_review_from_photo(
                _sharp_canvas(),
                gallery=gal,
                eligible_roster=roster,
                tournament_id="t1",
                match_id="m1",
                team_id="tm1",
                age_group_id="U14",
                photo_ref="media://t1/m1/ambig",
                session_id="sess_amb",
            )
            self.assertEqual(rec_res.faces[0].recognition_status, REC_STATUS_UNSURE)
            self.assertEqual(session.faces[0].review_state, REVIEW_STATE_NEEDS_CLARIFICATION)
            self.assertEqual(orch.get_attendance_summary(session).confirmed_attendance_count, 0)

            # Referee manually resolves ambiguity
            orch.select_different_player(
                session,
                face_id="sess_amb:face_000",
                referee_id="ref_1",
                selected_player_id="syn_a",
                comment="Verified visually",
            )
            self.assertEqual(orch.get_attendance_summary(session).confirmed_attendance_count, 1)

    def test_scenario_05_no_face_detected_creates_no_absence_or_attendance(self) -> None:
        orch = self._build_synthetic_orchestrator(group_rows=None, group_vec_by_x={})
        gal, roster = orch.build_team_gallery(
            [EnrolledPlayerRecord("syn_p1", _unit_vec({0: 1.0}), "P1", {"team_id": "tm1", "age_group_id": "U14"})],
            team_id="tm1",
            age_group_id="U14",
        )
        rec_res, session = orch.start_attendance_review_from_photo(
            _sharp_canvas(),
            gallery=gal,
            eligible_roster=roster,
            tournament_id="t1",
            match_id="m1",
            team_id="tm1",
            age_group_id="U14",
            photo_ref="media://t1/m1/empty",
            session_id="sess_zero",
        )
        self.assertEqual(rec_res.status, GROUP_STATUS_NOT_DETECTED)
        summary = orch.get_attendance_summary(session)
        self.assertEqual(summary.processing_status, GROUP_STATUS_NOT_DETECTED)
        self.assertEqual(summary.confirmed_attendance_count, 0)
        self.assertIn("no_faces_detected_in_photo_does_not_imply_player_absence", summary.warnings)

    def test_scenario_06_poor_quality_face_workflow(self) -> None:
        orch = self._build_synthetic_orchestrator(
            group_rows=np.array([_yunet_row(60, 60, 18, 22, 0.95)]),  # < 24px provisional min
            group_vec_by_x={},
        )
        gal, roster = orch.build_team_gallery(
            [EnrolledPlayerRecord("syn_p1", _unit_vec({0: 1.0}), "P1", {"team_id": "tm1", "age_group_id": "U14"})],
            team_id="tm1",
            age_group_id="U14",
        )
        _, session = orch.start_attendance_review_from_photo(
            _sharp_canvas(),
            gallery=gal,
            eligible_roster=roster,
            tournament_id="t1",
            match_id="m1",
            team_id="tm1",
            age_group_id="U14",
            photo_ref="media://t1/m1/poor",
            session_id="sess_poor",
        )
        self.assertEqual(session.faces[0].embedding_status, "skipped_quality_failed")
        with self.assertRaises(ReviewContractError):
            orch.confirm_suggested_player(session, face_id="sess_poor:face_000", referee_id="ref_1")

        orch.mark_face_unusable(
            session, face_id="sess_poor:face_000", referee_id="ref_1", comment="Distant blur"
        )
        self.assertEqual(session.faces[0].review_state, REVIEW_STATE_MARKED_UNUSABLE)
        summary = orch.get_attendance_summary(session)
        self.assertEqual(summary.marked_unusable, 1)
        self.assertEqual(summary.confirmed_attendance_count, 0)
        self.assertTrue(summary.ready_for_final_submission)

    def test_scenario_07_duplicate_player_assignment_and_prevention(self) -> None:
        v_p1 = _unit_vec({0: 1.0})
        orch = self._build_synthetic_orchestrator(
            group_rows=np.array([
                _yunet_row(40, 60, 120, 150, 0.96),
                _yunet_row(260, 60, 120, 150, 0.95),
            ]),
            group_vec_by_x={40: v_p1, 260: _unit_vec({0: 0.92, 1: 0.39})},
        )
        gal, roster = orch.build_team_gallery(
            [EnrolledPlayerRecord("syn_p1", v_p1, "Player One", {"team_id": "tm1", "age_group_id": "U14"})],
            team_id="tm1",
            age_group_id="U14",
        )
        _, session = orch.start_attendance_review_from_photo(
            _sharp_canvas(),
            gallery=gal,
            eligible_roster=roster,
            tournament_id="t1",
            match_id="m1",
            team_id="tm1",
            age_group_id="U14",
            photo_ref="media://t1/m1/dup",
            session_id="sess_dup",
        )
        # Global 1-to-1 suggests syn_p1 at most once; both competing faces flagged unsure
        suggested = [f.suggested_player_id for f in session.faces if f.suggested_player_id is not None]
        self.assertEqual(len(suggested), 1)
        self.assertEqual(orch.get_attendance_summary(session).conflicting_assignments_count, 2)

        # Referee manually assigns syn_p1 to face 0, then trying to assign syn_p1 to face 1 fails
        orch.select_different_player(
            session, face_id="sess_dup:face_000", referee_id="ref_1", selected_player_id="syn_p1"
        )
        with self.assertRaises(DuplicateAttendanceConflictError):
            orch.select_different_player(
                session, face_id="sess_dup:face_001", referee_id="ref_1", selected_player_id="syn_p1"
            )

    def test_scenario_08_team_and_age_group_scoping(self) -> None:
        v1 = _unit_vec({0: 1.0})
        v2 = _unit_vec({1: 1.0})
        orch = self._build_synthetic_orchestrator(
            group_rows=np.array([_yunet_row(60, 60, 120, 150, 0.96)]),
            group_vec_by_x={60: v2},  # Face looks like player from wrong age group!
        )
        all_enrolled = [
            EnrolledPlayerRecord("p_u14_a", v1, "Eligible Player", {"team_id": "team_a", "age_group_id": "U14"}),
            EnrolledPlayerRecord("p_u16_a", v2, "Older U16 Player", {"team_id": "team_a", "age_group_id": "U16"}),
            EnrolledPlayerRecord("p_u14_b", v2, "Other Team Player", {"team_id": "team_b", "age_group_id": "U14"}),
        ]
        gal, roster = orch.build_team_gallery(all_enrolled, team_id="team_a", age_group_id="U14")
        # Only p_u14_a enters the gallery and eligible roster!
        self.assertEqual([rp.player_id for rp in roster], ["p_u14_a"])
        self.assertEqual(gal.player_count, 1)

        _, session = orch.start_attendance_review_from_photo(
            _sharp_canvas(),
            gallery=gal,
            eligible_roster=roster,
            tournament_id="t1",
            match_id="m1",
            team_id="team_a",
            age_group_id="U14",
            photo_ref="media://t1/m1/scope",
            session_id="sess_scope",
        )
        self.assertEqual([p.player_id for p in orch.search_eligible_players(session, "")], ["p_u14_a"])
        with self.assertRaises(RosterEligibilityError):
            orch.select_different_player(
                session, face_id="sess_scope:face_000", referee_id="ref_1", selected_player_id="p_u16_a"
            )
        with self.assertRaises(RosterEligibilityError):
            orch.select_different_player(
                session, face_id="sess_scope:face_000", referee_id="ref_1", selected_player_id="p_u14_b"
            )

    def test_scenario_09_empty_gallery_produces_unrecognized_and_no_attendance(self) -> None:
        orch = self._build_synthetic_orchestrator(
            group_rows=np.array([_yunet_row(60, 60, 120, 150, 0.96)]),
            group_vec_by_x={60: _unit_vec({0: 1.0})},
        )
        gal, roster = orch.build_team_gallery([], team_id="tm1", age_group_id="U14")
        rec_res, session = orch.start_attendance_review_from_photo(
            _sharp_canvas(),
            gallery=gal,
            eligible_roster=roster,
            tournament_id="t1",
            match_id="m1",
            team_id="tm1",
            age_group_id="U14",
            photo_ref="media://t1/m1/empty_gal",
            session_id="sess_empty_gal",
        )
        self.assertEqual(rec_res.faces[0].recognition_status, REC_STATUS_UNRECOGNIZED)
        self.assertEqual(session.faces[0].review_state, REVIEW_STATE_NEEDS_CLARIFICATION)
        self.assertEqual(orch.get_attendance_summary(session).confirmed_attendance_count, 0)

    def test_scenario_10_and_privacy_failure_isolation_and_no_embedding_leaks(self) -> None:
        v1 = _unit_vec({0: 1.0})
        orch = self._build_synthetic_orchestrator(
            group_rows=np.array([
                _yunet_row(60, 60, 120, 150, 0.96),   # fail alignCrop
                _yunet_row(260, 60, 120, 150, 0.97),  # valid
            ]),
            group_vec_by_x={260: v1},
            fail_align_xs={60},
        )
        # Failed enrollment cannot enter gallery
        bad_enroll = orch.enroll_player(b"")
        with self.assertRaises(ValueError):
            orch.build_enrolled_player_from_result(
                bad_enroll, player_id="bad_p", display_name="Bad", team_id="tm1", age_group_id="U14"
            )

        # Invalid gallery embedding raises explicitly
        with self.assertRaises(ValueError):
            orch.build_team_gallery(
                [EnrolledPlayerRecord("bad", np.zeros((128,), dtype=np.float32), "Zero", {"team_id": "tm1", "age_group_id": "U14"})],
                team_id="tm1",
                age_group_id="U14",
            )

        # Invalid group image creates invalid_image session and zero attendance
        invalid_res, invalid_sess = orch.start_attendance_review_from_photo(
            b"\xff\xd8\xff\xe0corrupt",
            gallery=(),
            eligible_roster=(),
            tournament_id="t1",
            match_id="m1",
            team_id="tm1",
            age_group_id="U14",
            photo_ref="media://t1/m1/corrupt",
            session_id="sess_bad",
        )
        self.assertEqual(invalid_res.status, GROUP_STATUS_INVALID_IMAGE)
        self.assertEqual(orch.get_attendance_summary(invalid_sess).confirmed_attendance_count, 0)
        with self.assertRaises(InvalidStateTransitionError):
            orch.mark_face_unusable(invalid_sess, face_id="sess_bad:face_000", referee_id="ref_1")

        # Partial embedding failure: face 0 fails, face 1 continues cleanly & passes privacy checks
        gal, roster = orch.build_team_gallery(
            [EnrolledPlayerRecord("syn_p1", v1, "Player One", {"team_id": "tm1", "age_group_id": "U14"})],
            team_id="tm1",
            age_group_id="U14",
        )
        rec_res, session = orch.start_attendance_review_from_photo(
            _sharp_canvas(),
            gallery=gal,
            eligible_roster=roster,
            tournament_id="t1",
            match_id="m1",
            team_id="tm1",
            age_group_id="U14",
            photo_ref="media://t1/m1/partial",
            session_id="sess_partial",
        )
        self.assertEqual(rec_res.failed_embedding_faces, 1)
        self.assertEqual(rec_res.successful_embeddings, 1)
        orch.confirm_suggested_player(session, face_id="sess_partial:face_001", referee_id="ref_1")

        # Verify zero raw embeddings leak in any public dict or audit event
        for blob_obj in (
            rec_res.to_public_dict(),
            session.to_frontend_payload(),
            orch.get_attendance_summary(session).to_public_dict(),
        ):
            blob = json.dumps(blob_obj)
            self.assertNotIn('"embedding":', blob)
            self.assertNotIn('"embeddings":', blob)
            self.assertNotIn('"raw_embedding":', blob)


if __name__ == "__main__":
    unittest.main()
