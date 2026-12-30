# Stage 4B — Referee Review Workflow, State Transitions, and Attendance Contract

> **Scope:** Defines the architecture-ready domain contract linking Stage 4A group recognition suggestions to authorized referee decisions, confirmed attendance, and append-only audit history. FastAPI routes, Flutter UI screens, authentication, and database schemas are deferred to subsequent backend/mobile implementation stages.

## 1. End-to-End Recognition-to-Referee Workflow

1. **Photograph Submission & AI Suggestion Generation (Stage 4A):**
   - Authorized referee captures/uploads a team attendance photo for `(tournament_id, match_id, team_id, age_group_id)`.
   - Stage 4A validates the photograph, runs unmodified YuNet (`0.90 / 0.30 / 5000`) + conditional 50% fallback, runs per-face quality assessment (`GROUP_DEFAULT_QUALITY_CONFIG`), embeds quality-approved faces via SFace (`128`-D float32, in-memory only), scores against the team's enrolled gallery, and executes global 1-to-1 assignment (`linear_sum_assignment`).
   - Output is converted via `RefereeReviewSession.from_group_recognition()` into a frontend-safe session payload (`photo_ref`, per-face `face_crop_ref`, bounding boxes, candidates, similarity scores/margins, ambiguity flags, and warnings).
   - **Zero confirmed attendance records exist at session creation**, even when `recognition_status == "verified_candidate"`.
2. **Visual Referee Inspection (Mobile / Client Review):**
   - Referee views the full photograph with numbered bounding boxes alongside individual `face_crop_ref` thumbnails.
   - Faces in `pending_review` show the AI's primary suggested player; faces in `needs_clarification` highlight ambiguity/competition/unrecognized/quality failure codes (`score_margin`, competing detections, or `face_quality` reason).
3. **Explicit Referee Confirmation / Correction:**
   - For every detected face (`requires_referee_review = true`), the referee executes one of the explicit contract actions (`confirm_suggested_player`, `reject_suggested_player`, `select_different_player`, `mark_unrecognized`, `mark_unusable`, or `reopen_or_correct`).
   - Each action validates state transitions, team/age-group roster eligibility, and cross-face / cross-session duplicate prevention, and appends an immutable `ReviewAuditEvent`.
4. **Final Session Completion & Attendance Materialization:**
   - When `unresolved_count == 0` (`pending_review_count + needs_clarification_count == 0`) on a `processed` photo, `ready_for_final_submission = true`.
   - Confirmed faces (`ai_candidate_accepted`, `manually_assigned`) produce `ConfirmedAttendanceRecord` rows; absent/unseen players remain unrecorded from this photo (never inferred as absent from `not_detected` or partial coverage).

## 2. Referee Review States vs AI Recognition Statuses

AI recognition output and human attendance review are strictly separate fields:

| AI `recognition_status` (Stage 4A, immutable) | Initial Referee `review_state` | Auto-Confirmed Attendance? | Meaning |
|---|---|---|---|
| `verified_candidate` | `pending_review` | **No** | AI suggestion clears configured experimental criteria; awaits referee confirmation |
| `unsure` (ambiguous / contested / uncalibrated / below margin) | `needs_clarification` | **No** | Competing faces, small top-2 score margin, uncalibrated threshold, or marginal score |
| `unsure` (`skipped_quality_failed` / `failed` embedding) | `needs_clarification` | **No** | Detected face unusable automatically; referee inspects crop (`select_different_player` or `mark_unusable`) |
| `unrecognized` | `needs_clarification` | **No** | Quality OK face with empty gallery or no candidate above floor; referee assigns manually or marks unrecognized |
| Overall `not_detected` (`0` faces) | N/A (`faces = []`) | **No** | Session ends with warning; zero attendance modifications allowed |

### Valid State Transitions

```text
  pending_review ──────────┬── confirm_suggested_player ──► ai_candidate_accepted
                           ├── select_different_player  ──► manually_assigned
                           ├── mark_unrecognized        ──► marked_unrecognized
                           ├── mark_unusable            ──► marked_unusable
                           └── reject_suggested_player  ──► needs_clarification

  needs_clarification ─────┬── confirm_suggested_player ──► ai_candidate_accepted   (only if suggestion exists & not rejected & quality ok)
                           ├── select_different_player  ──► manually_assigned
                           ├── mark_unrecognized        ──► marked_unrecognized
                           └── mark_unusable            ──► marked_unusable

  {ai_candidate_accepted,
   manually_assigned,
   marked_unrecognized,
   marked_unusable} ───────┴── reopen_or_correct (comment required) ──► needs_clarification
```

### Forbidden / Invalid Transitions
- Applying any action directly to a session whose `processing_status != "processed"` (`invalid_image` or `not_detected`).
- Transitioning directly between two finalized states (e.g., `ai_candidate_accepted` → `manually_assigned`) without first calling `reopen_or_correct` with an explicit audit comment.
- Calling `confirm_suggested_player` when `suggested_player_id is None`, when `ai_suggestion_rejected == true`, or when `quality_passed == false` / `embedding_status != "ok"`.
- Calling `reopen_or_correct` or `reject_suggested_player` from a state that lacks a prior decision or suggestion (`reject_suggested_player` is valid only from `pending_review`).

## 3. Referee Actions Contract

| Action | Required Input | Validation Rules | Resulting State & Attendance Effect | Audit Event |
|---|---|---|---|---|
| `confirm_suggested_player` | `session_id`, `face_id`, `referee_id` | State in `{pending_review, needs_clarification}`; `suggested_player_id` present and not rejected; face quality/embedding OK; player in eligible team+age-group; no duplicate confirmation | `ai_candidate_accepted`; activates `ConfirmedAttendanceRecord` | Yes (`is_correction = true` if previously finalized) |
| `reject_suggested_player` | `session_id`, `face_id`, `referee_id`, optional `comment` | State == `pending_review`; `suggested_player_id` present | `needs_clarification`; marks AI suggestion rejected; no attendance created | Yes |
| `select_different_player` | `session_id`, `face_id`, `referee_id`, `selected_player_id`, optional override + mandatory `comment` | State in `{pending_review, needs_clarification}`; player belongs to session `(team_id, age_group_id)` (unless explicit authorized override + comment); no duplicate confirmation | `manually_assigned`; activates `ConfirmedAttendanceRecord` | Yes (`is_correction = true` if previously finalized) |
| `mark_unrecognized` | `session_id`, `face_id`, `referee_id`, optional `comment` | State in `{pending_review, needs_clarification}` | `marked_unrecognized`; no attendance created | Yes |
| `mark_unusable` | `session_id`, `face_id`, `referee_id`, `comment` required if `face_crop_ref` missing | State in `{pending_review, needs_clarification}` | `marked_unusable`; no attendance created | Yes |
| `reopen_or_correct` | `session_id`, `face_id`, `referee_id`, **mandatory** `comment` | Current state in finalized set | `needs_clarification`; clears active `confirmed_player_id` (suspends/revokes attendance record pending new choice) | Yes (`is_correction = true`) |

## 4. Attendance Rules & Stage 4A Interaction

1. **Human Confirmation Gate:** AI output (`verified_candidate` or otherwise) is advisory only. Only explicit `confirm_suggested_player` or `select_different_player` creates/activates a `ConfirmedAttendanceRecord`.
2. **Global 1-to-1 Suggestion vs Human Enforcement:** Stage 4A (`_solve_one_to_one_assignment`) prevents duplicate `assigned_player_id` proposals **within one photo** and flags competing detections (`competing_detections_for_player` → `needs_clarification`). Stage 4B adds hard enforcement **across referee edits and across photos in the same `(match_id, team_id)` event** via `_check_duplicate_player()`, raising `DuplicateAttendanceConflictError` if a player is already confirmed on another face or earlier event photo.
3. **Absence Non-Inference:** `not_detected` and unrecognized/missed players never create an `"absent"` status.
4. **Roster Scoping (`search_eligible_players`):** Manual search strictly filters to enrolled/rostered players matching `(session.team_id, session.age_group_id)`. Assigning a player outside that team/age group fails with `RosterEligibilityError` unless `allow_cross_roster_override=true` is explicitly authorized **and** accompanied by a non-empty audit `comment`.
5. **Reopen Preserves History:** Correcting an earlier attendance decision preserves the prior player ID and state inside immutable `ReviewAuditEvent` history (`previous_player_id`, `previous_review_state`, `is_correction=true`).

## 5. Failure Handling & Edge Cases

| Condition | Contract Behavior |
|---|---|
| Zero faces detected (`not_detected`) | Session `processing_status = "not_detected"`, warning `"no_faces_detected_in_photo_does_not_imply_player_absence"`, `faces = []`, review actions blocked; referee can take another photo or use team roster fallback externally |
| Invalid/corrupted photo (`invalid_image`) | `processing_status = "invalid_image"`, warning `"photo_processing_failed:<reason_code>"`, zero attendance side effects, review actions rejected |
| Multiple faces in team photo | Supported natively; each face gets stable `face_id` (`<session_id>:face_000..`) sorted deterministically |
| Poor-quality / failed-embedding faces | Retained in `faces[]` as `needs_clarification` with `quality_reason_code` / `embedding_status`; referee can visually assign manually (`select_different_player`) or `mark_unusable` |
| Empty or invalid gallery | Invalid gallery raises validation error before recognition (`build_validated_gallery`); valid empty gallery produces `unrecognized` + `"empty_player_gallery_manual_assignment_required"`, allowing manual roster selection |
| Competing detections for same player | Stage 4A flags `assigned_contested` / `unassigned_competing` → Stage 4B sets `needs_clarification`; duplicate guard prevents confirming both faces to the same player |
| Player already marked present in earlier session | `already_confirmed_in_event` blocks double confirmation with `DuplicateAttendanceConflictError`; face can be marked `unusable`/`unrecognized` or swapped cleanly |
| Referee session interruption | Backend persistence of `RefereeReviewSession` + `audit_events` allows resuming exact `review_state` per `face_id` with zero loss of prior confirmations or pending counts |
| Unavailable face crop (`face_crop_ref = null`) | Original photograph + `bbox` remain inspectable; `mark_unusable` requires an explicit comment when crop preview is missing |

## 6. Privacy & Security Requirements (Minors)

- **Mandatory guardian consent:** Backend enrollment and event gallery loading must admit only players with verified parent/legal-guardian consent (`consent_status == verified`).
- **Biometric isolation:** Raw 128-D SFace vectors never leave backend memory/encrypted storage and are strictly barred from recognition responses, referee UI payloads, URLs, logs, and `ReviewAuditEvent` records.
- **Controlled media references:** `photo_ref` and `face_crop_ref` must be opaque, short-lived, authorized references (e.g., `media://...` or signed backend endpoints), never server filesystem paths (`C:\...` or `/var/...` are rejected by `RefereeReviewSession.from_group_recognition()`).
- **Authorization & logical separation:** Only authenticated referees/officials assigned to the tournament/match may invoke review actions; recognition session tables, biometric templates, and attendance/audit tables must remain logically separated in backend storage.
