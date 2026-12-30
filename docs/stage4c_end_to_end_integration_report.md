# Stage 4C — Recognition Pipeline Integration & End-to-End Report

> **Integration Scope:** Connects Stage 3A (`PlayerEnrollmentPipeline`), Stage 4A (`build_validated_gallery`, `GroupRecognitionPipeline`), and Stage 4B (`RefereeReviewSession`) inside a stateless Python orchestrator ([`recognition/workflow.py`](../recognition/workflow.py)). Does not implement FastAPI endpoints, database persistence, authentication/guardian consent, or Flutter UI.

## 1. Inspected Existing Architecture

Reviewed all completed recognition modules and test suites (`enrollment.py`, `quality.py`, `duplicates.py`, `pipeline_common.py`, `gallery.py`, `group_recognition.py`, `review_contract.py`, `__init__.py`, and all test suites across Stage 2B–4B) plus the Stage 3A, 4A, and 4B reports.

- **Detection & embedding baseline preserved:** YuNet (`0.90 / 0.30 / 5000`), conditional 50% resize fallback on zero primary detections, SFace `alignCrop` (`112x112`), `128`-D L2-normalized `float32` embeddings, Stage 3A enrollment quality (`64 px`), Stage 4A group quality (`24 px` `GROUP_DEFAULT_QUALITY_CONFIG`), global 1-to-1 assignment (`linear_sum_assignment`), and Stage 4B referee confirmation gate.

## 2. Integration Gaps Discovered & Resolved

1. **Enrollment → Gallery/Roster Bridge Gap:** Stage 3A `EnrollmentResult` intentionally carries no player/team metadata, while Stage 4A `EnrolledPlayerRecord` and Stage 4B `RosterPlayer` carry `player_id`, `display_name`, `team_id`, and `age_group_id`. Added `AttendanceRecognitionOrchestrator.build_enrolled_player_from_result()` to reject non-`enrollment_ready` results cleanly and attach caller-supplied metadata into independent non-mutated `EnrolledPlayerRecord` + `RosterPlayer` pairs.
2. **Pre-Matching Team & Age-Group Filtering Gap:** Stage 4B `RefereeReviewSession.search_eligible_players()` enforces `(team_id, age_group_id)` scoping during manual search, whereas Stage 4A compares against whatever gallery is passed. Added `AttendanceRecognitionOrchestrator.build_team_gallery()` so gallery assembly filters enrolled players strictly by `(team_id, age_group_id)` prior to Stage 4A matching.
3. **Summary Conflict Counter:** Added `FinalAttendanceSummary.conflicting_assignments_count` alongside `warnings`, `audit_event_count`, and all Stage 4B review counts without altering Stage 4B's existing `RefereeReviewSession.get_review_summary()` keys.
4. **Package Exports (`recognition/__init__.py`):** Exported Stage 4B `review_contract` classes/constants and Stage 4C `workflow` classes cleanly in `recognition/__init__.py`. No circular dependencies exist (strict downward DAG).

## 3. Files Created & Modified

| File | Change | Role |
|---|---|---|
| [`recognition/workflow.py`](../recognition/workflow.py) | Created | `AttendanceRecognitionOrchestrator`, `FinalAttendanceSummary` |
| [`recognition/__init__.py`](../recognition/__init__.py) | Modified (backward-compatible) | Exported Stage 4B contract and Stage 4C orchestrator API |
| [`recognition/tests/test_end_to_end_workflow.py`](../recognition/tests/test_end_to_end_workflow.py) | Created | 9 test methods covering Scenarios 1–10 and privacy/data-integrity assertions |
| [`docs/stage4c_end_to_end_integration_report.md`](./stage4c_end_to_end_integration_report.md) | Created | This Stage 4C architecture and verification report |

## 4. End-to-End Architecture & Data Flow

```text
  [Enrollment Photo]
          │
          ▼  Stage 3A: PlayerEnrollmentPipeline (64px quality, YuNet+FB, SFace 128-D)
  EnrollmentResult (status="enrollment_ready", internal float32[128] embedding)
          │
          ▼  AttendanceRecognitionOrchestrator.build_enrolled_player_from_result()
  EnrolledPlayerRecord + RosterPlayer (team_id, age_group_id)
          │
          ▼  build_team_gallery() -> Stage 4A: build_validated_gallery()
  ValidatedPlayerGallery (team+age scoped, in-memory normalized templates)
          │
  [Group Photo] ──► Stage 4A: GroupRecognitionPipeline (24px group quality, 1-to-1 assignment)
          │
          ▼  GroupRecognitionResult (zero embeddings exposed; AI statuses only)
  AttendanceRecognitionOrchestrator.create_review_session() -> Stage 4B: RefereeReviewSession
          │
          ├── Initial state: pending_review / needs_clarification (0 attendance created!)
          │
          ▼  Referee Actions (confirm / reject / select_different / mark_unrecognized / mark_unusable / reopen)
  Append-Only ReviewAuditEvent[]  +  ConfirmedAttendanceRecord[]  +  FinalAttendanceSummary
```

## 5. Error Handling & Privacy Protection

- **Error propagation without silent attendance mutation:** Failed enrollments cannot enter `build_team_gallery()` (`ValueError`); invalid gallery embeddings (`zeros`, `NaN`, `Inf`, wrong shape) raise `ValueError` before recognition; invalid/corrupted group photos and zero-face photos create non-reviewable sessions (`invalid_image` / `not_detected`) with zero attendance records; single-face quality or embedding failures preserve their explicit `reason_code` while sibling faces finish normally.
- **Privacy invariants verified by tests:** Neither `GroupRecognitionResult.to_public_dict()`, `RefereeReviewSession.to_frontend_payload()`, `FinalAttendanceSummary.to_public_dict()`, nor `ReviewAuditEvent.to_public_dict()` contains `"embedding":`, `"embeddings":`, or raw numeric embedding arrays. Zero temporary biometric files are written to disk.

## 6. End-to-End & Regression Test Coverage

All 10 Stage 4C end-to-end scenarios plus privacy/integrity assertions are verified in [`recognition/tests/test_end_to_end_workflow.py`](../recognition/tests/test_end_to_end_workflow.py) alongside the full Stage 2B, Stage 2C, Stage 3A, Stage 4A, and Stage 4B test suites:

- **Scenario 1:** Real ONNX YuNet+SFace portrait enrollments (`55_69.jpg`, `55_527.jpg`) → validated team gallery → real football group photo (`36_Football_Football_36_106.jpg`) → review session created with zero initial attendance.
- **Scenarios 2 & 3:** Referee confirms AI candidate (`confirm_suggested_player`) and rejects/corrects another (`reject_suggested_player` → `select_different_player`), preserving original AI predictions and full audit history.
- **Scenario 4:** Both uncalibrated (`None`) and close-score ambiguous recognitions remain `unsure` / `needs_clarification` until explicit referee resolution.
- **Scenario 5:** Zero-face image preserves `not_detected` + warning `"no_faces_detected_in_photo_does_not_imply_player_absence"` with zero attendance.
- **Scenario 6:** Poor-quality face (`18x22`) fails `24px` group quality check, rejects AI confirmation, and completes cleanly via `mark_face_unusable`.
- **Scenario 7:** Competing faces trigger global 1-to-1 single assignment + `conflicting_assignments_count == 2`, and duplicate referee confirmation raises `DuplicateAttendanceConflictError`.
- **Scenario 8:** Team/age-group gallery filtering and `RosterEligibilityError` block cross-team/cross-age-group assignments.
- **Scenario 9:** Empty gallery marks faces `unrecognized` (`empty_gallery`) with zero automatic attendance.
- **Scenario 10 & Privacy:** Rejects invalid enrollments/galleries/photos, isolates per-face `alignment_failed` without blocking sibling faces, and passes JSON serialization leak checks.

## 7. Known Limitations & Backend Dependencies Remaining

1. **No consented tournament dataset:** `GroupMatchingConfig.experimental_verification_threshold` remains uncalibrated (`None` by default); calibration requires authorized player enrollment + matchday photographs.
2. **Backend/DB layer deferred:** FastAPI endpoints, database persistence for encrypted templates, signed media URL issuance for `photo_ref`/`face_crop_ref`, referee JWT authorization, and verifiable parent/legal-guardian consent enforcement belong to `backend/`.
3. **Mobile UI deferred:** Flutter screens (`mobile/`) for referee bounding-box inspection and confirmation belong to frontend integration.
