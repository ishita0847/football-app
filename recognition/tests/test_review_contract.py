"""Automated contract, state-transition, duplicate-prevention, and privacy tests for Stage 4B."""

from pathlib import Path
import json
import sys
import unittest
import numpy as np

ROOT = Path(__file__).resolve().parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from recognition.group_recognition import (  # noqa: E402
    GROUP_STATUS_INVALID_IMAGE,
    GROUP_STATUS_NOT_DETECTED,
    GROUP_STATUS_PROCESSED,
    REC_STATUS_UNRECOGNIZED,
    REC_STATUS_UNSURE,
    REC_STATUS_VERIFIED_CANDIDATE,
    CandidateMatch,
    DetectedFaceRecognitionRecord,
    GroupRecognitionResult,
    GroupTimingBreakdown,
)
from recognition.quality import FaceQualityResult  # noqa: E402
from recognition.review_contract import (  # noqa: E402
    ACTION_CONFIRM_SUGGESTED,
    ACTION_MARK_UNRECOGNIZED,
    ACTION_MARK_UNUSABLE,
    ACTION_REJECT_SUGGESTED,
    ACTION_REOPEN_OR_CORRECT,
    ACTION_SELECT_DIFFERENT,
    REVIEW_STATE_AI_ACCEPTED,
    REVIEW_STATE_MANUALLY_ASSIGNED,
    REVIEW_STATE_MARKED_UNRECOGNIZED,
    REVIEW_STATE_MARKED_UNUSABLE,
    REVIEW_STATE_NEEDS_CLARIFICATION,
    REVIEW_STATE_PENDING,
    DuplicateAttendanceConflictError,
    InvalidStateTransitionError,
    RefereeReviewSession,
    ReviewContractError,
    RosterEligibilityError,
    RosterPlayer,
)


def _quality(passed: bool = True, reason: str = "ok") -> FaceQualityResult:
    return FaceQualityResult(
        passed=passed,
        reason_code=reason,
        detail=reason,
        bbox_width_px=80.0 if passed else 18.0,
        bbox_height_px=100.0 if passed else 22.0,
        visible_box_ratio=1.0,
        inter_eye_px=34.0 if passed else 8.0,
        laplacian_variance=140.0,
        mean_brightness=125.0,
        contrast_std=38.0,
        dark_clip_ratio=0.0,
        bright_clip_ratio=0.0,
        roll_deg=1.0,
        yaw_asymmetry=0.08,
        pitch_ratio=0.52,
        landmarks_within_box=True,
    )


def _sample_group_result() -> GroupRecognitionResult:
    faces = (
        DetectedFaceRecognitionRecord(
            face_index=0,
            bbox=(40.0, 50.0, 80.0, 100.0),
            landmarks=((60.0, 85.0), (96.0, 85.0), (78.0, 105.0), (64.0, 125.0), (92.0, 125.0)),
            detection_confidence=0.96,
            quality=_quality(True, "ok"),
            embedding_status="ok",
            top_candidates=(
                CandidateMatch("syn_p1", 0.91, "Player One"),
                CandidateMatch("syn_p2", 0.42, "Player Two"),
            ),
            assigned_player_id="syn_p1",
            assigned_similarity=0.91,
            assignment_status="assigned",
            recognition_status=REC_STATUS_VERIFIED_CANDIDATE,
            reason_code="experimental_threshold_met",
        ),
        DetectedFaceRecognitionRecord(
            face_index=1,
            bbox=(180.0, 50.0, 80.0, 100.0),
            landmarks=((200.0, 85.0), (236.0, 85.0), (218.0, 105.0), (204.0, 125.0), (232.0, 125.0)),
            detection_confidence=0.94,
            quality=_quality(True, "ok"),
            embedding_status="ok",
            top_candidates=(
                CandidateMatch("syn_p1", 0.87, "Player One"),
                CandidateMatch("syn_p2", 0.85, "Player Two"),
            ),
            assigned_player_id=None,
            assigned_similarity=None,
            assignment_status="unassigned_competing",
            recognition_status=REC_STATUS_UNSURE,
            reason_code="competing_detections_for_player",
        ),
        DetectedFaceRecognitionRecord(
            face_index=2,
            bbox=(320.0, 50.0, 80.0, 100.0),
            landmarks=((340.0, 85.0), (376.0, 85.0), (358.0, 105.0), (344.0, 125.0), (372.0, 125.0)),
            detection_confidence=0.93,
            quality=_quality(True, "ok"),
            embedding_status="ok",
            top_candidates=(CandidateMatch("syn_p3", 0.18, "Player Three"),),
            assigned_player_id=None,
            assigned_similarity=None,
            assignment_status="unassigned",
            recognition_status=REC_STATUS_UNRECOGNIZED,
            reason_code="no_candidate_above_threshold",
        ),
        DetectedFaceRecognitionRecord(
            face_index=3,
            bbox=(460.0, 70.0, 18.0, 22.0),
            landmarks=((465.0, 78.0), (473.0, 78.0), (469.0, 82.0), (466.0, 86.0), (472.0, 86.0)),
            detection_confidence=0.91,
            quality=_quality(False, "face_too_small"),
            embedding_status="skipped_quality_failed",
            top_candidates=(),
            assigned_player_id=None,
            assigned_similarity=None,
            assignment_status="not_eligible",
            recognition_status=REC_STATUS_UNSURE,
            reason_code="face_too_small",
        ),
    )
    return GroupRecognitionResult(
        status=GROUP_STATUS_PROCESSED,
        reason_code="ok",
        used_fallback=False,
        detected_faces=4,
        quality_approved_faces=3,
        successful_embeddings=3,
        failed_quality_faces=1,
        failed_embedding_faces=0,
        gallery_player_count=3,
        timing_ms=GroupTimingBreakdown(1.0, 45.0, 0.0, 2.0, 1.5, 42.0, 0.5, 92.0),
        processing_time_ms=92.0,
        faces=faces,
    )


def _roster() -> list[RosterPlayer]:
    return [
        RosterPlayer("syn_p1", "Player One", "team_u14_a", "U14", "7", True),
        RosterPlayer("syn_p2", "Player Two", "team_u14_a", "U14", "9", True),
        RosterPlayer("syn_p3", "Player Three", "team_u14_a", "U14", "11", True),
        RosterPlayer("syn_p4", "Player Four", "team_u14_a", "U14", "4", False),
    ]


class TestStage4BReviewContract(unittest.TestCase):
    def _new_session(self, already_confirmed=()) -> RefereeReviewSession:
        return RefereeReviewSession.from_group_recognition(
            _sample_group_result(),
            tournament_id="tourn_spring_2026",
            match_id="match_012",
            team_id="team_u14_a",
            age_group_id="U14",
            photo_ref="media://sessions/rec_abc123/photo",
            eligible_roster=_roster(),
            already_confirmed_in_event=already_confirmed,
            session_id="rec_abc123",
            processed_at_utc="2026-12-30T15:30:00Z",
        )

    def test_ai_verified_candidate_never_auto_confirms_attendance(self) -> None:
        session = self._new_session()
        self.assertEqual(session.faces[0].recognition_status, REC_STATUS_VERIFIED_CANDIDATE)
        self.assertEqual(session.faces[0].review_state, REVIEW_STATE_PENDING)
        self.assertEqual(session.faces[1].review_state, REVIEW_STATE_NEEDS_CLARIFICATION)
        self.assertEqual(session.faces[2].review_state, REVIEW_STATE_NEEDS_CLARIFICATION)
        self.assertEqual(session.faces[3].review_state, REVIEW_STATE_NEEDS_CLARIFICATION)
        self.assertEqual(session.get_confirmed_attendance_records(), [])
        self.assertEqual(session.audit_events, [])

        summary = session.get_review_summary()
        self.assertEqual(summary["confirmed_attendance_count"], 0)
        self.assertEqual(summary["pending_review_count"], 1)
        self.assertEqual(summary["needs_clarification_count"], 3)
        self.assertFalse(summary["ready_for_final_submission"])

    def test_valid_transitions_and_audit_trail_on_corrections(self) -> None:
        session = self._new_session()

        # 1. Confirm suggested player on face 0
        e1 = session.apply_action(
            face_id="rec_abc123:face_000",
            action=ACTION_CONFIRM_SUGGESTED,
            referee_id="ref_01",
            timestamp_utc="2026-12-30T15:31:00Z",
        )
        self.assertEqual(session.faces[0].review_state, REVIEW_STATE_AI_ACCEPTED)
        self.assertFalse(e1.is_correction)
        self.assertEqual(e1.previous_player_id, None)
        self.assertEqual(e1.new_player_id, "syn_p1")

        # 2. Complete other faces cleanly
        session.apply_action(
            face_id="rec_abc123:face_001",
            action=ACTION_SELECT_DIFFERENT,
            referee_id="ref_01",
            selected_player_id="syn_p2",
        )
        session.apply_action(
            face_id="rec_abc123:face_002",
            action=ACTION_MARK_UNRECOGNIZED,
            referee_id="ref_01",
            comment="Spectator near touchline",
        )
        session.apply_action(
            face_id="rec_abc123:face_003",
            action=ACTION_MARK_UNUSABLE,
            referee_id="ref_01",
            comment="Too distant",
        )
        summary = session.get_review_summary()
        self.assertTrue(summary["ready_for_final_submission"])
        self.assertEqual(summary["confirmed_attendance_count"], 2)
        self.assertEqual(summary["unrecognized_count"], 1)
        self.assertEqual(summary["unusable_count"], 1)

        # 3. Reopen face 0 (correction requires comment) and assign syn_p4 instead
        with self.assertRaises(ReviewContractError):
            session.apply_action(
                face_id="rec_abc123:face_000",
                action=ACTION_REOPEN_OR_CORRECT,
                referee_id="ref_01",
            )

        e_reopen = session.apply_action(
            face_id="rec_abc123:face_000",
            action=ACTION_REOPEN_OR_CORRECT,
            referee_id="ref_02",
            comment="Wrong twin identified; checking jersey #4",
        )
        self.assertTrue(e_reopen.is_correction)
        self.assertEqual(e_reopen.previous_review_state, REVIEW_STATE_AI_ACCEPTED)
        self.assertEqual(e_reopen.new_review_state, REVIEW_STATE_NEEDS_CLARIFICATION)
        self.assertEqual(e_reopen.previous_player_id, "syn_p1")
        self.assertIsNone(e_reopen.new_player_id)
        # Reopened face is no longer counted as confirmed attendance until re-decided
        self.assertEqual(len(session.get_confirmed_attendance_records()), 1)

        e_fix = session.apply_action(
            face_id="rec_abc123:face_000",
            action=ACTION_SELECT_DIFFERENT,
            referee_id="ref_02",
            selected_player_id="syn_p4",
            comment="Confirmed jersey #4 visually",
        )
        self.assertTrue(e_fix.is_correction)
        self.assertEqual(e_fix.new_review_state, REVIEW_STATE_MANUALLY_ASSIGNED)
        self.assertEqual(e_fix.new_player_id, "syn_p4")
        confirmed_ids = {r.player_id for r in session.get_confirmed_attendance_records()}
        self.assertEqual(confirmed_ids, {"syn_p2", "syn_p4"})
        self.assertEqual(len(session.audit_events), 6)

    def test_invalid_transitions_rejected(self) -> None:
        session = self._new_session()

        # Cannot confirm without suggested player (face 2 is unrecognized)
        with self.assertRaises(ReviewContractError):
            session.apply_action(
                face_id="rec_abc123:face_002",
                action=ACTION_CONFIRM_SUGGESTED,
                referee_id="ref_01",
            )

        # Cannot confirm quality-failed face 3 even if someone tried
        with self.assertRaises(ReviewContractError):
            session.apply_action(
                face_id="rec_abc123:face_003",
                action=ACTION_CONFIRM_SUGGESTED,
                referee_id="ref_01",
            )

        # Reject AI suggestion -> blocks direct confirm afterwards
        session.apply_action(
            face_id="rec_abc123:face_000",
            action=ACTION_REJECT_SUGGESTED,
            referee_id="ref_01",
            comment="Looks like another player",
        )
        self.assertEqual(session.faces[0].review_state, REVIEW_STATE_NEEDS_CLARIFICATION)
        with self.assertRaises(InvalidStateTransitionError):
            session.apply_action(
                face_id="rec_abc123:face_000",
                action=ACTION_CONFIRM_SUGGESTED,
                referee_id="ref_01",
            )

        # Cannot directly mark unrecognized from finalized state without reopen
        session.apply_action(
            face_id="rec_abc123:face_000",
            action=ACTION_MARK_UNRECOGNIZED,
            referee_id="ref_01",
        )
        with self.assertRaises(InvalidStateTransitionError):
            session.apply_action(
                face_id="rec_abc123:face_000",
                action=ACTION_SELECT_DIFFERENT,
                referee_id="ref_01",
                selected_player_id="syn_p2",
            )

    def test_duplicate_attendance_and_roster_scope_prevention(self) -> None:
        session = self._new_session()
        session.apply_action(
            face_id="rec_abc123:face_000",
            action=ACTION_CONFIRM_SUGGESTED,
            referee_id="ref_01",
        )

        # Cannot also assign syn_p1 to face 1 in the same session
        with self.assertRaises(DuplicateAttendanceConflictError):
            session.apply_action(
                face_id="rec_abc123:face_001",
                action=ACTION_SELECT_DIFFERENT,
                referee_id="ref_01",
                selected_player_id="syn_p1",
            )

        # Cannot confirm a player already marked present in an earlier session of the same event
        session_prior = self._new_session(already_confirmed=["syn_p2"])
        with self.assertRaises(DuplicateAttendanceConflictError):
            session_prior.apply_action(
                face_id="rec_abc123:face_001",
                action=ACTION_SELECT_DIFFERENT,
                referee_id="ref_01",
                selected_player_id="syn_p2",
            )

        # Cannot assign player from wrong team / age group without authorized override + comment
        outsider = RosterPlayer("other_u16", "Older Player", "team_u16_b", "U16", "10", True)
        with self.assertRaises(RosterEligibilityError):
            session.apply_action(
                face_id="rec_abc123:face_002",
                action=ACTION_SELECT_DIFFERENT,
                referee_id="ref_01",
                selected_player_id="other_u16",
            )
        with self.assertRaises(RosterEligibilityError):
            session.apply_action(
                face_id="rec_abc123:face_002",
                action=ACTION_SELECT_DIFFERENT,
                referee_id="ref_01",
                selected_player_id="other_u16",
                allow_cross_roster_override=True,
                cross_roster_player=outsider,
                comment="",  # Mandatory comment missing
            )

        # Explicit authorized override with comment succeeds and logs audit event
        ev_override = session.apply_action(
            face_id="rec_abc123:face_002",
            action=ACTION_SELECT_DIFFERENT,
            referee_id="ref_01",
            selected_player_id="other_u16",
            allow_cross_roster_override=True,
            cross_roster_player=outsider,
            comment="Tournament director approved guest substitute",
        )
        self.assertEqual(ev_override.new_player_id, "other_u16")

    def test_privacy_guards_and_failed_session_handling(self) -> None:
        # Private filesystem path must be rejected in public contract photo_ref
        with self.assertRaises(ReviewContractError):
            RefereeReviewSession.from_group_recognition(
                _sample_group_result(),
                tournament_id="t1",
                match_id="m1",
                team_id="tm1",
                age_group_id="U14",
                photo_ref=r"C:\private\uploads\raw.jpg",
            )

        session = self._new_session()
        session.apply_action(
            face_id="rec_abc123:face_000",
            action=ACTION_CONFIRM_SUGGESTED,
            referee_id="ref_01",
        )
        payload = session.to_frontend_payload()
        serialized = json.dumps(payload)
        self.assertNotIn('"embedding":', serialized)
        self.assertNotIn('"embeddings":', serialized)
        self.assertNotIn('"raw_embedding":', serialized)
        for face_dict in payload["faces"]:
            self.assertNotIn("embedding", face_dict)
            self.assertNotIn("embeddings", face_dict)
        self.assertNotIn("tensor", serialized)
        self.assertNotIn("C:\\", serialized)
        self.assertNotIn("token", serialized)
        for ev in session.audit_events:
            ev_json = json.dumps(ev.to_public_dict())
            self.assertNotIn("embedding", ev_json)

        # Failed / zero-face photo sessions cannot produce attendance or accept review actions
        zero_res = GroupRecognitionResult(
            status=GROUP_STATUS_NOT_DETECTED,
            reason_code="no_face_detected",
            used_fallback=True,
            detected_faces=0,
            quality_approved_faces=0,
            successful_embeddings=0,
            failed_quality_faces=0,
            failed_embedding_faces=0,
            gallery_player_count=3,
            timing_ms=GroupTimingBreakdown(1.0, 20.0, 10.0, 0.0, 0.0, 0.0, 0.0, 31.0),
            processing_time_ms=31.0,
            faces=(),
        )
        zero_sess = RefereeReviewSession.from_group_recognition(
            zero_res,
            tournament_id="t1",
            match_id="m1",
            team_id="tm1",
            age_group_id="U14",
            photo_ref="media://sessions/zero_1/photo",
        )
        self.assertEqual(zero_sess.get_confirmed_attendance_records(), [])
        self.assertIn("no_faces_detected_in_photo_does_not_imply_player_absence", zero_sess.warnings)

        err_res = GroupRecognitionResult(
            status=GROUP_STATUS_INVALID_IMAGE,
            reason_code="corrupted_or_unreadable_image",
            used_fallback=False,
            detected_faces=0,
            quality_approved_faces=0,
            successful_embeddings=0,
            failed_quality_faces=0,
            failed_embedding_faces=0,
            gallery_player_count=3,
            timing_ms=GroupTimingBreakdown(1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0),
            processing_time_ms=1.0,
            faces=(),
        )
        err_sess = RefereeReviewSession.from_group_recognition(
            err_res,
            tournament_id="t1",
            match_id="m1",
            team_id="tm1",
            age_group_id="U14",
            photo_ref="media://sessions/err_1/photo",
        )
        self.assertFalse(err_sess.get_review_summary()["ready_for_final_submission"])
        with self.assertRaises(InvalidStateTransitionError):
            err_sess.apply_action(
                face_id="missing",
                action=ACTION_MARK_UNUSABLE,
                referee_id="ref_01",
            )


if __name__ == "__main__":
    unittest.main()
