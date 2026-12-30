"""Stage 4C — End-to-end recognition workflow orchestrator.

Coordinates existing completed components without duplicating detection,
quality, alignment, embedding, assignment, or review state-machine logic:
    PlayerEnrollmentPipeline (3A)
        -> build_validated_gallery (4A)
        -> GroupRecognitionPipeline (4A)
        -> RefereeReviewSession (4B)
        -> Explicit Referee Actions -> Confirmed Attendance + Audit Trail

Stateless and storage-agnostic: does not persist databases, files, or raw
biometric embeddings, and never exposes embeddings in public summaries.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Sequence
import sys
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from recognition.enrollment import (  # noqa: E402
    STATUS_ENROLLMENT_READY,
    EnrollmentConfig,
    EnrollmentResult,
    PlayerEnrollmentPipeline,
)
from recognition.gallery import (  # noqa: E402
    EnrolledPlayerRecord,
    GalleryConfig,
    ValidatedPlayerGallery,
    build_validated_gallery,
)
from recognition.group_recognition import (  # noqa: E402
    GroupRecognitionConfig,
    GroupRecognitionPipeline,
    GroupRecognitionResult,
)
from recognition.review_contract import (  # noqa: E402
    ACTION_CONFIRM_SUGGESTED,
    ACTION_MARK_UNRECOGNIZED,
    ACTION_MARK_UNUSABLE,
    ACTION_REJECT_SUGGESTED,
    ACTION_REOPEN_OR_CORRECT,
    ACTION_SELECT_DIFFERENT,
    RefereeReviewSession,
    ReviewAuditEvent,
    RosterPlayer,
)


@dataclass(frozen=True)
class FinalAttendanceSummary:
    """Frontend/backend-safe summary of session review progress and confirmed attendance."""

    session_id: str
    processing_status: str
    ready_for_final_submission: bool
    total_detected_faces: int
    pending_reviews: int
    needs_clarification: int
    confirmed_attendance_count: int
    marked_unrecognized: int
    marked_unusable: int
    conflicting_assignments_count: int
    warnings: tuple[str, ...]
    confirmed_attendance: tuple[dict, ...]
    audit_event_count: int
    audit_events: tuple[dict, ...]

    def to_public_dict(self) -> dict:
        return {
            "session_id": self.session_id,
            "processing_status": self.processing_status,
            "ready_for_final_submission": self.ready_for_final_submission,
            "total_detected_faces": self.total_detected_faces,
            "pending_reviews": self.pending_reviews,
            "needs_clarification": self.needs_clarification,
            "confirmed_attendance_count": self.confirmed_attendance_count,
            "marked_unrecognized": self.marked_unrecognized,
            "marked_unusable": self.marked_unusable,
            "conflicting_assignments_count": self.conflicting_assignments_count,
            "warnings": list(self.warnings),
            "confirmed_attendance": list(self.confirmed_attendance),
            "audit_event_count": self.audit_event_count,
            "audit_events": list(self.audit_events),
        }


class AttendanceRecognitionOrchestrator:
    """Thin coordinator across enrollment (3A), gallery & matching (4A), and review (4B)."""

    def __init__(
        self,
        enrollment_pipeline: PlayerEnrollmentPipeline | None = None,
        group_pipeline: GroupRecognitionPipeline | None = None,
        enrollment_config: EnrollmentConfig | None = None,
        group_config: GroupRecognitionConfig | None = None,
    ) -> None:
        self.enrollment_pipeline = enrollment_pipeline or PlayerEnrollmentPipeline(
            config=enrollment_config
        )
        self.group_pipeline = group_pipeline or GroupRecognitionPipeline(config=group_config)

    # ------------------------------------------------------------------
    # A. Player enrollment & record conversion
    # ------------------------------------------------------------------
    def enroll_player(
        self,
        image_source: str | Path | bytes | np.ndarray,
        filename: str | None = None,
    ) -> EnrollmentResult:
        """Delegate registration photograph validation and embedding to Stage 3A."""
        if isinstance(image_source, (str, Path)):
            return self.enrollment_pipeline.enroll_from_path(image_source)
        if isinstance(image_source, (bytes, bytearray)):
            return self.enrollment_pipeline.enroll_from_bytes(
                bytes(image_source), filename=filename
            )
        return self.enrollment_pipeline.enroll_image(image_source)

    @staticmethod
    def build_enrolled_player_from_result(
        enrollment_result: EnrollmentResult,
        *,
        player_id: str,
        display_name: str,
        team_id: str,
        age_group_id: str,
        jersey_number: str | None = None,
    ) -> tuple[EnrolledPlayerRecord, RosterPlayer]:
        """Convert a successful `enrollment_ready` result into Stage 4A gallery + Stage 4B roster records."""
        if (
            enrollment_result.status != STATUS_ENROLLMENT_READY
            or enrollment_result.embedding is None
        ):
            raise ValueError(
                f"Cannot register player {player_id!r}: enrollment status is "
                f"{enrollment_result.status!r} ({enrollment_result.reason_code!r})."
            )

        rec = EnrolledPlayerRecord(
            player_id=player_id,
            embedding=np.array(enrollment_result.embedding, dtype=np.float32, copy=True),
            display_name=display_name,
            metadata={
                "team_id": team_id,
                "age_group_id": age_group_id,
                "jersey_number": jersey_number,
            },
        )
        roster_player = RosterPlayer(
            player_id=player_id,
            display_name=display_name,
            team_id=team_id,
            age_group_id=age_group_id,
            jersey_number=jersey_number,
            has_enrolled_face=True,
        )
        return rec, roster_player

    # ------------------------------------------------------------------
    # B. Eligible team & age-group gallery construction
    # ------------------------------------------------------------------
    @staticmethod
    def build_team_gallery(
        enrolled_records: Sequence[EnrolledPlayerRecord],
        *,
        team_id: str,
        age_group_id: str,
        roster_players: Sequence[RosterPlayer] | None = None,
        gallery_config: GalleryConfig | None = None,
    ) -> tuple[ValidatedPlayerGallery, list[RosterPlayer]]:
        """Filter enrolled records to the active team + age group and validate via Stage 4A."""
        eligible_roster_map: dict[str, RosterPlayer] = {}
        if roster_players is not None:
            for rp in roster_players:
                if rp.team_id == team_id and rp.age_group_id == age_group_id:
                    eligible_roster_map[rp.player_id] = rp

        filtered_records: list[EnrolledPlayerRecord] = []
        for rec in enrolled_records:
            meta = rec.metadata or {}
            rec_team = meta.get("team_id")
            rec_age = meta.get("age_group_id")

            # Enforce team/age-group scoping if present on metadata or explicit roster list
            if roster_players is not None:
                if rec.player_id not in eligible_roster_map:
                    continue
            if rec_team is not None and rec_team != team_id:
                continue
            if rec_age is not None and rec_age != age_group_id:
                continue

            filtered_records.append(rec)
            if rec.player_id not in eligible_roster_map and rec_team == team_id and rec_age == age_group_id:
                eligible_roster_map[rec.player_id] = RosterPlayer(
                    player_id=rec.player_id,
                    display_name=rec.display_name or rec.player_id,
                    team_id=team_id,
                    age_group_id=age_group_id,
                    jersey_number=meta.get("jersey_number"),
                    has_enrolled_face=True,
                )

        validated_gallery = build_validated_gallery(filtered_records, config=gallery_config)
        eligible_roster = sorted(
            eligible_roster_map.values(),
            key=lambda p: (p.display_name.lower(), p.player_id),
        )
        return validated_gallery, eligible_roster

    # ------------------------------------------------------------------
    # C. Group photograph recognition
    # ------------------------------------------------------------------
    def recognize_group_photo(
        self,
        image_source: str | Path | bytes | np.ndarray,
        gallery: ValidatedPlayerGallery | Sequence[EnrolledPlayerRecord] = (),
        filename: str | None = None,
    ) -> GroupRecognitionResult:
        """Delegate group-photo processing to Stage 4A without mutating attendance."""
        if isinstance(image_source, (str, Path)):
            return self.group_pipeline.recognize_from_path(image_source, gallery=gallery)
        if isinstance(image_source, (bytes, bytearray)):
            return self.group_pipeline.recognize_from_bytes(
                bytes(image_source), gallery=gallery, filename=filename
            )
        return self.group_pipeline.recognize_image(image_source, gallery=gallery)

    # ------------------------------------------------------------------
    # D. Referee review session creation
    # ------------------------------------------------------------------
    @staticmethod
    def create_review_session(
        recognition_result: GroupRecognitionResult,
        *,
        tournament_id: str,
        match_id: str,
        team_id: str,
        age_group_id: str,
        photo_ref: str,
        eligible_roster: Sequence[RosterPlayer] = (),
        already_confirmed_in_event: Sequence[str] = (),
        session_id: str | None = None,
        crop_refs_by_index: dict[int, str | None] | None = None,
        processed_at_utc: str | None = None,
    ) -> RefereeReviewSession:
        """Convert Stage 4A output into a Stage 4B `RefereeReviewSession` with zero confirmed attendance."""
        return RefereeReviewSession.from_group_recognition(
            recognition_result,
            tournament_id=tournament_id,
            match_id=match_id,
            team_id=team_id,
            age_group_id=age_group_id,
            photo_ref=photo_ref,
            eligible_roster=eligible_roster,
            already_confirmed_in_event=already_confirmed_in_event,
            session_id=session_id,
            crop_refs_by_index=crop_refs_by_index,
            processed_at_utc=processed_at_utc,
        )

    def start_attendance_review_from_photo(
        self,
        image_source: str | Path | bytes | np.ndarray,
        *,
        gallery: ValidatedPlayerGallery | Sequence[EnrolledPlayerRecord],
        eligible_roster: Sequence[RosterPlayer],
        tournament_id: str,
        match_id: str,
        team_id: str,
        age_group_id: str,
        photo_ref: str,
        already_confirmed_in_event: Sequence[str] = (),
        session_id: str | None = None,
        filename: str | None = None,
    ) -> tuple[GroupRecognitionResult, RefereeReviewSession]:
        """Run group recognition (Stage 4A) and open a referee review session (Stage 4B)."""
        rec_result = self.recognize_group_photo(image_source, gallery=gallery, filename=filename)
        session = self.create_review_session(
            rec_result,
            tournament_id=tournament_id,
            match_id=match_id,
            team_id=team_id,
            age_group_id=age_group_id,
            photo_ref=photo_ref,
            eligible_roster=eligible_roster,
            already_confirmed_in_event=already_confirmed_in_event,
            session_id=session_id,
        )
        return rec_result, session

    # ------------------------------------------------------------------
    # E. Referee review action delegation (delegates strictly to Stage 4B)
    # ------------------------------------------------------------------
    @staticmethod
    def apply_review_action(session: RefereeReviewSession, **kwargs) -> ReviewAuditEvent:
        return session.apply_action(**kwargs)

    @staticmethod
    def confirm_suggested_player(
        session: RefereeReviewSession,
        *,
        face_id: str,
        referee_id: str,
        comment: str | None = None,
        timestamp_utc: str | None = None,
    ) -> ReviewAuditEvent:
        return session.apply_action(
            face_id=face_id,
            action=ACTION_CONFIRM_SUGGESTED,
            referee_id=referee_id,
            comment=comment,
            timestamp_utc=timestamp_utc,
        )

    @staticmethod
    def reject_suggested_player(
        session: RefereeReviewSession,
        *,
        face_id: str,
        referee_id: str,
        comment: str | None = None,
        timestamp_utc: str | None = None,
    ) -> ReviewAuditEvent:
        return session.apply_action(
            face_id=face_id,
            action=ACTION_REJECT_SUGGESTED,
            referee_id=referee_id,
            comment=comment,
            timestamp_utc=timestamp_utc,
        )

    @staticmethod
    def select_different_player(
        session: RefereeReviewSession,
        *,
        face_id: str,
        referee_id: str,
        selected_player_id: str,
        comment: str | None = None,
        allow_cross_roster_override: bool = False,
        cross_roster_player: RosterPlayer | None = None,
        timestamp_utc: str | None = None,
    ) -> ReviewAuditEvent:
        return session.apply_action(
            face_id=face_id,
            action=ACTION_SELECT_DIFFERENT,
            referee_id=referee_id,
            selected_player_id=selected_player_id,
            comment=comment,
            allow_cross_roster_override=allow_cross_roster_override,
            cross_roster_player=cross_roster_player,
            timestamp_utc=timestamp_utc,
        )

    @staticmethod
    def mark_face_unrecognized(
        session: RefereeReviewSession,
        *,
        face_id: str,
        referee_id: str,
        comment: str | None = None,
        timestamp_utc: str | None = None,
    ) -> ReviewAuditEvent:
        return session.apply_action(
            face_id=face_id,
            action=ACTION_MARK_UNRECOGNIZED,
            referee_id=referee_id,
            comment=comment,
            timestamp_utc=timestamp_utc,
        )

    @staticmethod
    def mark_face_unusable(
        session: RefereeReviewSession,
        *,
        face_id: str,
        referee_id: str,
        comment: str | None = None,
        timestamp_utc: str | None = None,
    ) -> ReviewAuditEvent:
        return session.apply_action(
            face_id=face_id,
            action=ACTION_MARK_UNUSABLE,
            referee_id=referee_id,
            comment=comment,
            timestamp_utc=timestamp_utc,
        )

    @staticmethod
    def reopen_or_correct_decision(
        session: RefereeReviewSession,
        *,
        face_id: str,
        referee_id: str,
        comment: str,
        timestamp_utc: str | None = None,
    ) -> ReviewAuditEvent:
        return session.apply_action(
            face_id=face_id,
            action=ACTION_REOPEN_OR_CORRECT,
            referee_id=referee_id,
            comment=comment,
            timestamp_utc=timestamp_utc,
        )

    @staticmethod
    def search_eligible_players(session: RefereeReviewSession, query: str = "") -> list[RosterPlayer]:
        return session.search_eligible_players(query)

    # ------------------------------------------------------------------
    # F. Final attendance summary
    # ------------------------------------------------------------------
    @staticmethod
    def get_attendance_summary(session: RefereeReviewSession) -> FinalAttendanceSummary:
        rev_sum = session.get_review_summary()
        confirmed = tuple(r.to_public_dict() for r in session.get_confirmed_attendance_records())
        audits = tuple(e.to_public_dict() for e in session.audit_events)
        conflicting_cnt = sum(
            1
            for f in session.faces
            if f.assignment_status in {"assigned_contested", "unassigned_competing"}
            or f.reason_code == "competing_detections_for_player"
        )
        return FinalAttendanceSummary(
            session_id=session.session_id,
            processing_status=session.processing_status,
            ready_for_final_submission=bool(rev_sum["ready_for_final_submission"]),
            total_detected_faces=int(rev_sum["total_detected_faces"]),
            pending_reviews=int(rev_sum["pending_review_count"]),
            needs_clarification=int(rev_sum["needs_clarification_count"]),
            confirmed_attendance_count=int(rev_sum["confirmed_attendance_count"]),
            marked_unrecognized=int(rev_sum["unrecognized_count"]),
            marked_unusable=int(rev_sum["unusable_count"]),
            conflicting_assignments_count=conflicting_cnt,
            warnings=session.warnings,
            confirmed_attendance=confirmed,
            audit_event_count=len(audits),
            audit_events=audits,
        )
