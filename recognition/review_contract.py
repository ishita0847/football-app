"""Stage 4B — Recognition results, referee review state machine, and audit contract.

Storage-agnostic, framework-neutral domain contract translating Stage 4A
`GroupRecognitionResult` outputs into frontend-safe referee review sessions,
attendance confirmations, and append-only audit events.

Does NOT implement FastAPI routes, database persistence, authentication, or
Flutter UI, and never exposes raw biometric embeddings or private file paths.
"""

from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Sequence
import sys
import uuid

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from recognition.group_recognition import (  # noqa: E402
    GROUP_STATUS_INVALID_IMAGE,
    GROUP_STATUS_NOT_DETECTED,
    GROUP_STATUS_PROCESSED,
    REC_STATUS_UNSURE,
    REC_STATUS_VERIFIED_CANDIDATE,
    DetectedFaceRecognitionRecord,
    GroupRecognitionResult,
)

# Referee review lifecycle states (strictly distinct from AI recognition_status)
REVIEW_STATE_PENDING = "pending_review"
REVIEW_STATE_NEEDS_CLARIFICATION = "needs_clarification"
REVIEW_STATE_AI_ACCEPTED = "ai_candidate_accepted"
REVIEW_STATE_MANUALLY_ASSIGNED = "manually_assigned"
REVIEW_STATE_MARKED_UNRECOGNIZED = "marked_unrecognized"
REVIEW_STATE_MARKED_UNUSABLE = "marked_unusable"

ALL_REVIEW_STATES = {
    REVIEW_STATE_PENDING,
    REVIEW_STATE_NEEDS_CLARIFICATION,
    REVIEW_STATE_AI_ACCEPTED,
    REVIEW_STATE_MANUALLY_ASSIGNED,
    REVIEW_STATE_MARKED_UNRECOGNIZED,
    REVIEW_STATE_MARKED_UNUSABLE,
}

INITIAL_REVIEW_STATES = {REVIEW_STATE_PENDING, REVIEW_STATE_NEEDS_CLARIFICATION}
CONFIRMED_ATTENDANCE_STATES = {REVIEW_STATE_AI_ACCEPTED, REVIEW_STATE_MANUALLY_ASSIGNED}
FINALIZED_REVIEW_STATES = {
    REVIEW_STATE_AI_ACCEPTED,
    REVIEW_STATE_MANUALLY_ASSIGNED,
    REVIEW_STATE_MARKED_UNRECOGNIZED,
    REVIEW_STATE_MARKED_UNUSABLE,
}

# Referee actions
ACTION_CONFIRM_SUGGESTED = "confirm_suggested_player"
ACTION_REJECT_SUGGESTED = "reject_suggested_player"
ACTION_SELECT_DIFFERENT = "select_different_player"
ACTION_MARK_UNRECOGNIZED = "mark_unrecognized"
ACTION_MARK_UNUSABLE = "mark_unusable"
ACTION_REOPEN_OR_CORRECT = "reopen_or_correct"

VALID_ACTIONS = {
    ACTION_CONFIRM_SUGGESTED,
    ACTION_REJECT_SUGGESTED,
    ACTION_SELECT_DIFFERENT,
    ACTION_MARK_UNRECOGNIZED,
    ACTION_MARK_UNUSABLE,
    ACTION_REOPEN_OR_CORRECT,
}

# Allowed transitions keyed by current_state -> action -> next_state
ALLOWED_ACTION_TRANSITIONS: dict[str, dict[str, str]] = {
    REVIEW_STATE_PENDING: {
        ACTION_CONFIRM_SUGGESTED: REVIEW_STATE_AI_ACCEPTED,
        ACTION_REJECT_SUGGESTED: REVIEW_STATE_NEEDS_CLARIFICATION,
        ACTION_SELECT_DIFFERENT: REVIEW_STATE_MANUALLY_ASSIGNED,
        ACTION_MARK_UNRECOGNIZED: REVIEW_STATE_MARKED_UNRECOGNIZED,
        ACTION_MARK_UNUSABLE: REVIEW_STATE_MARKED_UNUSABLE,
    },
    REVIEW_STATE_NEEDS_CLARIFICATION: {
        ACTION_CONFIRM_SUGGESTED: REVIEW_STATE_AI_ACCEPTED,
        ACTION_SELECT_DIFFERENT: REVIEW_STATE_MANUALLY_ASSIGNED,
        ACTION_MARK_UNRECOGNIZED: REVIEW_STATE_MARKED_UNRECOGNIZED,
        ACTION_MARK_UNUSABLE: REVIEW_STATE_MARKED_UNUSABLE,
    },
    REVIEW_STATE_AI_ACCEPTED: {
        ACTION_REOPEN_OR_CORRECT: REVIEW_STATE_NEEDS_CLARIFICATION,
    },
    REVIEW_STATE_MANUALLY_ASSIGNED: {
        ACTION_REOPEN_OR_CORRECT: REVIEW_STATE_NEEDS_CLARIFICATION,
    },
    REVIEW_STATE_MARKED_UNRECOGNIZED: {
        ACTION_REOPEN_OR_CORRECT: REVIEW_STATE_NEEDS_CLARIFICATION,
    },
    REVIEW_STATE_MARKED_UNUSABLE: {
        ACTION_REOPEN_OR_CORRECT: REVIEW_STATE_NEEDS_CLARIFICATION,
    },
}


class ReviewContractError(ValueError):
    """Base contract validation error."""


class InvalidStateTransitionError(ReviewContractError):
    """Raised when a referee action violates allowed state transitions."""


class DuplicateAttendanceConflictError(ReviewContractError):
    """Raised when confirming a player already confirmed in the event/session."""


class RosterEligibilityError(ReviewContractError):
    """Raised when assigning a player outside the permitted team/age-group roster."""


@dataclass(frozen=True)
class RosterPlayer:
    """Eligible enrolled player summary visible in manual search for a team + age group."""

    player_id: str
    display_name: str
    team_id: str
    age_group_id: str
    jersey_number: str | None = None
    has_enrolled_face: bool = True

    def to_public_dict(self) -> dict:
        return {
            "player_id": self.player_id,
            "display_name": self.display_name,
            "team_id": self.team_id,
            "age_group_id": self.age_group_id,
            "jersey_number": self.jersey_number,
            "has_enrolled_face": self.has_enrolled_face,
        }


@dataclass(frozen=True)
class ReviewAuditEvent:
    """Append-only audit record capturing who made or corrected each decision."""

    audit_event_id: str
    session_id: str
    face_id: str
    tournament_id: str
    match_id: str
    team_id: str
    age_group_id: str
    action: str
    previous_review_state: str
    new_review_state: str
    previous_player_id: str | None
    new_player_id: str | None
    referee_id: str
    timestamp_utc: str
    comment: str | None
    is_correction: bool

    def to_public_dict(self) -> dict:
        return {
            "audit_event_id": self.audit_event_id,
            "session_id": self.session_id,
            "face_id": self.face_id,
            "tournament_id": self.tournament_id,
            "match_id": self.match_id,
            "team_id": self.team_id,
            "age_group_id": self.age_group_id,
            "action": self.action,
            "previous_review_state": self.previous_review_state,
            "new_review_state": self.new_review_state,
            "previous_player_id": self.previous_player_id,
            "new_player_id": self.new_player_id,
            "referee_id": self.referee_id,
            "timestamp_utc": self.timestamp_utc,
            "comment": self.comment,
            "is_correction": self.is_correction,
        }


@dataclass(frozen=True)
class ConfirmedAttendanceRecord:
    """Final event attendance record created strictly by explicit referee confirmation."""

    player_id: str
    display_name: str | None
    match_id: str
    team_id: str
    age_group_id: str
    source_session_id: str
    source_face_id: str
    confirmed_by_referee_id: str
    confirmed_at_utc: str
    decision_source: str  # "ai_candidate_accepted" | "manually_assigned"

    def to_public_dict(self) -> dict:
        return {
            "player_id": self.player_id,
            "display_name": self.display_name,
            "match_id": self.match_id,
            "team_id": self.team_id,
            "age_group_id": self.age_group_id,
            "source_session_id": self.source_session_id,
            "source_face_id": self.source_face_id,
            "confirmed_by_referee_id": self.confirmed_by_referee_id,
            "confirmed_at_utc": self.confirmed_at_utc,
            "decision_source": self.decision_source,
        }


@dataclass
class FaceReviewItem:
    """Contract item representing one detected face's AI output + mutable referee state."""

    face_id: str
    face_index: int
    bbox: tuple[float, float, float, float]
    face_crop_ref: str | None
    detection_confidence: float
    quality_passed: bool
    quality_reason_code: str
    embedding_status: str
    recognition_status: str
    reason_code: str
    assignment_status: str
    suggested_player_id: str | None
    suggested_display_name: str | None
    best_similarity: float | None
    second_best_similarity: float | None
    score_margin: float | None
    is_ambiguous: bool
    ambiguity_reason: str | None
    candidates: tuple[dict, ...]
    requires_referee_review: bool
    review_state: str
    confirmed_player_id: str | None = None
    confirmed_display_name: str | None = None
    has_been_finalized_before: bool = False
    ai_suggestion_rejected: bool = False
    last_reviewed_by: str | None = None
    last_reviewed_at_utc: str | None = None
    last_comment: str | None = None

    def to_public_dict(self) -> dict:
        """Frontend-safe representation containing zero embeddings or local paths."""
        return {
            "face_id": self.face_id,
            "face_index": self.face_index,
            "bbox": [round(v, 2) for v in self.bbox],
            "face_crop_ref": self.face_crop_ref,
            "detection_confidence": round(self.detection_confidence, 6),
            "quality_status": "passed" if self.quality_passed else "failed",
            "quality_reason_code": self.quality_reason_code,
            "embedding_status": self.embedding_status,
            "recognition_status": self.recognition_status,
            "reason_code": self.reason_code,
            "assignment_status": self.assignment_status,
            "suggested_player_id": self.suggested_player_id,
            "suggested_display_name": self.suggested_display_name,
            "best_similarity": (
                round(self.best_similarity, 6) if self.best_similarity is not None else None
            ),
            "second_best_similarity": (
                round(self.second_best_similarity, 6)
                if self.second_best_similarity is not None
                else None
            ),
            "score_margin": (
                round(self.score_margin, 6) if self.score_margin is not None else None
            ),
            "ambiguity": {
                "is_ambiguous": self.is_ambiguous,
                "reason": self.ambiguity_reason,
            },
            "candidates": list(self.candidates),
            "requires_referee_review": self.requires_referee_review,
            "review_state": self.review_state,
            "confirmed_player_id": self.confirmed_player_id,
            "confirmed_display_name": self.confirmed_display_name,
            "last_reviewed_by": self.last_reviewed_by,
            "last_reviewed_at_utc": self.last_reviewed_at_utc,
            "last_comment": self.last_comment,
        }


def _now_utc_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _compute_ambiguity(face: DetectedFaceRecognitionRecord) -> tuple[bool, str | None]:
    if face.embedding_status != "ok":
        return True, f"unusable_face:{face.reason_code}"
    if face.assignment_status in {"assigned_ambiguous", "assigned_contested", "unassigned_competing"}:
        return True, face.reason_code
    if face.recognition_status == REC_STATUS_UNSURE:
        return True, face.reason_code
    return False, None


def _build_face_review_item(
    session_id: str,
    face: DetectedFaceRecognitionRecord,
    face_crop_ref: str | None,
) -> FaceReviewItem:
    face_id = f"{session_id}:face_{face.face_index:03d}"
    cands = tuple(c.to_dict() for c in face.top_candidates)
    best_sim = (
        face.assigned_similarity
        if face.assigned_similarity is not None
        else (face.top_candidates[0].cosine_similarity if face.top_candidates else None)
    )
    second_sim = face.top_candidates[1].cosine_similarity if len(face.top_candidates) >= 2 else None
    margin = (best_sim - second_sim) if (best_sim is not None and second_sim is not None) else None
    is_ambig, ambig_reason = _compute_ambiguity(face)

    sugg_pid = face.assigned_player_id
    sugg_name = None
    if sugg_pid is not None:
        for c in face.top_candidates:
            if c.player_id == sugg_pid:
                sugg_name = c.display_name
                break

    # Even verified_candidate starts in pending_review; nothing is auto-confirmed!
    initial_state = (
        REVIEW_STATE_NEEDS_CLARIFICATION
        if (is_ambig or face.recognition_status != REC_STATUS_VERIFIED_CANDIDATE)
        else REVIEW_STATE_PENDING
    )

    return FaceReviewItem(
        face_id=face_id,
        face_index=face.face_index,
        bbox=face.bbox,
        face_crop_ref=face_crop_ref,
        detection_confidence=face.detection_confidence,
        quality_passed=face.quality.passed,
        quality_reason_code=face.quality.reason_code,
        embedding_status=face.embedding_status,
        recognition_status=face.recognition_status,
        reason_code=face.reason_code,
        assignment_status=face.assignment_status,
        suggested_player_id=sugg_pid,
        suggested_display_name=sugg_name,
        best_similarity=best_sim,
        second_best_similarity=second_sim,
        score_margin=margin,
        is_ambiguous=is_ambig,
        ambiguity_reason=ambig_reason,
        candidates=cands,
        requires_referee_review=True,
        review_state=initial_state,
    )


@dataclass
class RefereeReviewSession:
    """In-memory state machine enforcing Stage 4B review, attendance, and audit contracts."""

    session_id: str
    tournament_id: str
    match_id: str
    team_id: str
    age_group_id: str
    photo_ref: str
    processed_at_utc: str
    processing_status: str
    processing_reason_code: str
    used_fallback: bool
    detected_faces: int
    quality_approved_faces: int
    successful_embeddings: int
    failed_quality_faces: int
    failed_embedding_faces: int
    warnings: tuple[str, ...]
    faces: list[FaceReviewItem]
    eligible_roster: dict[str, RosterPlayer] = field(default_factory=dict)
    already_confirmed_in_event: set[str] = field(default_factory=set)
    audit_events: list[ReviewAuditEvent] = field(default_factory=list)

    @classmethod
    def from_group_recognition(
        cls,
        result: GroupRecognitionResult,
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
    ) -> "RefereeReviewSession":
        """Create a review session from Stage 4A output with ZERO pre-confirmed attendance."""
        if not photo_ref or "/" not in photo_ref and not photo_ref.startswith("media://"):
            # Encourage opaque API/signed refs rather than exposing OS paths
            if ":\\" in photo_ref or photo_ref.startswith("/"):
                raise ReviewContractError("photo_ref must be an opaque media reference, not a private filesystem path.")

        sid = session_id or f"rec_{uuid.uuid4().hex[:12]}"
        ts = processed_at_utc or _now_utc_iso()

        warnings: list[str] = []
        if result.status == GROUP_STATUS_INVALID_IMAGE:
            warnings.append(f"photo_processing_failed:{result.reason_code}")
        elif result.status == GROUP_STATUS_NOT_DETECTED:
            warnings.append("no_faces_detected_in_photo_does_not_imply_player_absence")
        if result.used_fallback and result.detected_faces > 0:
            warnings.append("conditional_50pct_detection_fallback_used")
        if result.gallery_player_count == 0 and result.status == GROUP_STATUS_PROCESSED:
            warnings.append("empty_player_gallery_manual_assignment_required")
        if result.failed_quality_faces > 0:
            warnings.append(f"quality_failed_faces:{result.failed_quality_faces}")
        if result.failed_embedding_faces > 0:
            warnings.append(f"embedding_failed_faces:{result.failed_embedding_faces}")

        crop_map = crop_refs_by_index or {}
        face_items = [
            _build_face_review_item(
                sid,
                f,
                crop_map.get(f.face_index, f"{photo_ref}/faces/{f.face_index:03d}"),
            )
            for f in result.faces
        ]
        if any(item.is_ambiguous for item in face_items):
            warnings.append("one_or_more_faces_require_clarification")

        roster_map = {p.player_id: p for p in eligible_roster}
        return cls(
            session_id=sid,
            tournament_id=tournament_id,
            match_id=match_id,
            team_id=team_id,
            age_group_id=age_group_id,
            photo_ref=photo_ref,
            processed_at_utc=ts,
            processing_status=result.status,
            processing_reason_code=result.reason_code,
            used_fallback=result.used_fallback,
            detected_faces=result.detected_faces,
            quality_approved_faces=result.quality_approved_faces,
            successful_embeddings=result.successful_embeddings,
            failed_quality_faces=result.failed_quality_faces,
            failed_embedding_faces=result.failed_embedding_faces,
            warnings=tuple(warnings),
            faces=face_items,
            eligible_roster=roster_map,
            already_confirmed_in_event=set(already_confirmed_in_event),
        )

    def _get_face(self, face_id: str) -> FaceReviewItem:
        for f in self.faces:
            if f.face_id == face_id:
                return f
        raise ReviewContractError(f"Unknown face_id {face_id!r} in session {self.session_id!r}.")

    def _check_duplicate_player(self, player_id: str, exclude_face_id: str) -> None:
        if player_id in self.already_confirmed_in_event:
            raise DuplicateAttendanceConflictError(
                f"Player {player_id!r} is already confirmed in match {self.match_id!r} / team {self.team_id!r}."
            )
        for other in self.faces:
            if other.face_id == exclude_face_id:
                continue
            if other.review_state in CONFIRMED_ATTENDANCE_STATES and other.confirmed_player_id == player_id:
                raise DuplicateAttendanceConflictError(
                    f"Player {player_id!r} is already confirmed on face {other.face_id!r} in this session."
                )

    def search_eligible_players(self, query: str = "") -> list[RosterPlayer]:
        """Search eligible roster restricted strictly to this session's team and age group."""
        q = query.strip().lower()
        matches = [
            p for p in self.eligible_roster.values()
            if p.team_id == self.team_id
            and p.age_group_id == self.age_group_id
            and (
                not q
                or q in p.player_id.lower()
                or q in p.display_name.lower()
                or (p.jersey_number and q in p.jersey_number.lower())
            )
        ]
        matches.sort(key=lambda p: (p.display_name.lower(), p.player_id))
        return matches

    def apply_action(
        self,
        *,
        face_id: str,
        action: str,
        referee_id: str,
        selected_player_id: str | None = None,
        comment: str | None = None,
        allow_cross_roster_override: bool = False,
        cross_roster_player: RosterPlayer | None = None,
        timestamp_utc: str | None = None,
    ) -> ReviewAuditEvent:
        """Apply a referee review action, enforcing state transitions, eligibility, duplicate checks, and audit logging."""
        if self.processing_status != GROUP_STATUS_PROCESSED:
            raise InvalidStateTransitionError(
                f"Cannot review faces when photo processing status is {self.processing_status!r}."
            )
        if not referee_id or not referee_id.strip():
            raise ReviewContractError("Authorized referee_id is required.")
        if action not in VALID_ACTIONS:
            raise ReviewContractError(f"Unsupported referee action: {action!r}")

        face = self._get_face(face_id)
        prev_state = face.review_state
        prev_pid = face.confirmed_player_id

        allowed_for_state = ALLOWED_ACTION_TRANSITIONS.get(prev_state, {})
        if action not in allowed_for_state:
            raise InvalidStateTransitionError(
                f"Action {action!r} is not allowed from review_state {prev_state!r}."
            )
        next_state = allowed_for_state[action]
        ts = timestamp_utc or _now_utc_iso()
        clean_comment = comment.strip() if isinstance(comment, str) and comment.strip() else None

        new_pid: str | None = None
        new_name: str | None = None

        if action == ACTION_CONFIRM_SUGGESTED:
            if face.suggested_player_id is None:
                raise ReviewContractError(
                    f"Cannot confirm suggested player: face {face_id!r} has no suggested_player_id."
                )
            if face.ai_suggestion_rejected:
                raise InvalidStateTransitionError(
                    "Cannot confirm previously rejected AI suggestion; use select_different_player."
                )
            if not face.quality_passed or face.embedding_status != "ok":
                raise InvalidStateTransitionError(
                    "Cannot confirm AI suggestion on an unusable/quality-failed face."
                )
            cand_pid = face.suggested_player_id
            if cand_pid not in self.eligible_roster and not allow_cross_roster_override:
                raise RosterEligibilityError(
                    f"Suggested player {cand_pid!r} is not in eligible roster for team {self.team_id!r} / {self.age_group_id!r}."
                )
            self._check_duplicate_player(cand_pid, exclude_face_id=face_id)
            new_pid = cand_pid
            new_name = (
                self.eligible_roster[cand_pid].display_name
                if cand_pid in self.eligible_roster
                else face.suggested_display_name
            )

        elif action == ACTION_REJECT_SUGGESTED:
            if face.suggested_player_id is None:
                raise ReviewContractError(
                    f"Cannot reject suggested player: face {face_id!r} has no AI suggestion."
                )
            face.ai_suggestion_rejected = True

        elif action == ACTION_SELECT_DIFFERENT:
            if not selected_player_id or not selected_player_id.strip():
                raise ReviewContractError("selected_player_id is required for select_different_player.")
            pid = selected_player_id.strip()
            roster_entry = self.eligible_roster.get(pid)
            if roster_entry is None:
                if allow_cross_roster_override and cross_roster_player is not None and cross_roster_player.player_id == pid:
                    if not clean_comment:
                        raise RosterEligibilityError(
                            "Explicit audit comment is required for authorized cross-team/age-group override."
                        )
                    roster_entry = cross_roster_player
                else:
                    raise RosterEligibilityError(
                        f"Player {pid!r} does not belong to eligible team {self.team_id!r} / age group {self.age_group_id!r}."
                    )
            else:
                if (roster_entry.team_id != self.team_id or roster_entry.age_group_id != self.age_group_id) and not (
                    allow_cross_roster_override and clean_comment
                ):
                    raise RosterEligibilityError(
                        f"Player {pid!r} team/age-group mismatch requires authorized override with comment."
                    )

            self._check_duplicate_player(pid, exclude_face_id=face_id)
            new_pid = pid
            new_name = roster_entry.display_name

        elif action == ACTION_MARK_UNRECOGNIZED:
            new_pid = None
            new_name = None

        elif action == ACTION_MARK_UNUSABLE:
            if face.face_crop_ref is None and not clean_comment:
                raise ReviewContractError(
                    "Audit comment is required when marking a face unusable without a crop reference."
                )
            new_pid = None
            new_name = None

        elif action == ACTION_REOPEN_OR_CORRECT:
            if not clean_comment:
                raise ReviewContractError(
                    "Audit comment explaining the reason for reopening/correcting a finalized decision is required."
                )
            new_pid = None
            new_name = None

        is_correction = (action == ACTION_REOPEN_OR_CORRECT) or face.has_been_finalized_before

        face.review_state = next_state
        face.confirmed_player_id = new_pid
        face.confirmed_display_name = new_name
        face.last_reviewed_by = referee_id.strip()
        face.last_reviewed_at_utc = ts
        face.last_comment = clean_comment
        if next_state in FINALIZED_REVIEW_STATES:
            face.has_been_finalized_before = True

        event = ReviewAuditEvent(
            audit_event_id=f"aud_{uuid.uuid4().hex[:12]}",
            session_id=self.session_id,
            face_id=face.face_id,
            tournament_id=self.tournament_id,
            match_id=self.match_id,
            team_id=self.team_id,
            age_group_id=self.age_group_id,
            action=action,
            previous_review_state=prev_state,
            new_review_state=next_state,
            previous_player_id=prev_pid,
            new_player_id=new_pid,
            referee_id=referee_id.strip(),
            timestamp_utc=ts,
            comment=clean_comment,
            is_correction=is_correction,
        )
        self.audit_events.append(event)
        return event

    def get_confirmed_attendance_records(self) -> list[ConfirmedAttendanceRecord]:
        """Return confirmed attendance records strictly from referee-confirmed faces."""
        records: list[ConfirmedAttendanceRecord] = []
        for f in self.faces:
            if f.review_state in CONFIRMED_ATTENDANCE_STATES and f.confirmed_player_id is not None:
                records.append(
                    ConfirmedAttendanceRecord(
                        player_id=f.confirmed_player_id,
                        display_name=f.confirmed_display_name,
                        match_id=self.match_id,
                        team_id=self.team_id,
                        age_group_id=self.age_group_id,
                        source_session_id=self.session_id,
                        source_face_id=f.face_id,
                        confirmed_by_referee_id=f.last_reviewed_by or "",
                        confirmed_at_utc=f.last_reviewed_at_utc or self.processed_at_utc,
                        decision_source=f.review_state,
                    )
                )
        return records

    def get_review_summary(self) -> dict:
        """Compute frontend review progress counts and readiness status."""
        pending_cnt = sum(1 for f in self.faces if f.review_state == REVIEW_STATE_PENDING)
        clarify_cnt = sum(1 for f in self.faces if f.review_state == REVIEW_STATE_NEEDS_CLARIFICATION)
        confirmed_cnt = sum(1 for f in self.faces if f.review_state in CONFIRMED_ATTENDANCE_STATES)
        unrec_cnt = sum(1 for f in self.faces if f.review_state == REVIEW_STATE_MARKED_UNRECOGNIZED)
        unusable_cnt = sum(1 for f in self.faces if f.review_state == REVIEW_STATE_MARKED_UNUSABLE)
        unresolved = pending_cnt + clarify_cnt
        return {
            "total_detected_faces": self.detected_faces,
            "pending_review_count": pending_cnt,
            "needs_clarification_count": clarify_cnt,
            "unresolved_count": unresolved,
            "confirmed_attendance_count": confirmed_cnt,
            "unrecognized_count": unrec_cnt,
            "unusable_count": unusable_cnt,
            "ready_for_final_submission": (
                self.processing_status == GROUP_STATUS_PROCESSED and unresolved == 0
            ),
        }

    def to_frontend_payload(self) -> dict:
        """Frontend-safe review session payload containing zero embeddings or private paths."""
        return {
            "contract_version": "4B.1",
            "session_id": self.session_id,
            "context": {
                "tournament_id": self.tournament_id,
                "match_id": self.match_id,
                "team_id": self.team_id,
                "age_group_id": self.age_group_id,
            },
            "photo_ref": self.photo_ref,
            "processed_at_utc": self.processed_at_utc,
            "processing_status": self.processing_status,
            "processing_reason_code": self.processing_reason_code,
            "used_fallback": self.used_fallback,
            "detected_faces": self.detected_faces,
            "quality_approved_faces": self.quality_approved_faces,
            "successful_embeddings": self.successful_embeddings,
            "failed_quality_faces": self.failed_quality_faces,
            "failed_embedding_faces": self.failed_embedding_faces,
            "warnings": list(self.warnings),
            "review_summary": self.get_review_summary(),
            "faces": [f.to_public_dict() for f in self.faces],
            "confirmed_attendance": [r.to_public_dict() for r in self.get_confirmed_attendance_records()],
            "eligible_roster_count": len(self.eligible_roster),
            "audit_event_count": len(self.audit_events),
        }
