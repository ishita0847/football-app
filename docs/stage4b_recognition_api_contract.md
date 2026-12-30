# Stage 4B — Recognition Results & Referee Review API-Neutral JSON Contract

> **Contract Version:** `4B.1`
> **Scope:** API-neutral JSON schemas and example payloads for converting Stage 4A group-photo outputs into frontend-safe referee review payloads, referee action requests, and append-only audit events. Does not implement FastAPI endpoints or Flutter UI.

## 1. Backend-Only vs Frontend-Exposed Field Separation

| Category | Fields | Visibility |
|---|---|---|
| **Backend-only (never sent to Flutter/UI)** | Raw `128`-D SFace enrollment & query embeddings, NumPy/ONNX intermediate tensors, YuNet raw landmark matrices (unless needed internally), server filesystem paths (`C:\...`, `/tmp/...`), DB primary secrets/signing keys, guardian identity documents | **Restricted to `backend/` & `recognition/`** |
| **Frontend-exposed (safe referee review payload)** | `session_id`, tournament/match/team/age-group IDs, opaque authorized `photo_ref` & `face_crop_ref`, `processing_status`, `warnings`, `review_summary` counts, `faces[]` (`face_id`, `bbox`, `quality_status`, `quality_reason_code`, `recognition_status`, `candidates[]` with `player_id`, `display_name`, `cosine_similarity`, `score_margin`, `ambiguity`, `requires_referee_review`, `review_state`), `confirmed_attendance[]` | **Exposed to authorized referee client** |

## 2. JSON Schema — Group Photograph Recognition & Review Session

```json
{
  "$schema": "https://json-schema.org/draft/2020-12/schema",
  "title": "Stage4BRefereeReviewSessionPayload",
  "type": "object",
  "additionalProperties": false,
  "required": [
    "contract_version",
    "session_id",
    "context",
    "photo_ref",
    "processed_at_utc",
    "processing_status",
    "processing_reason_code",
    "used_fallback",
    "detected_faces",
    "quality_approved_faces",
    "successful_embeddings",
    "failed_quality_faces",
    "failed_embedding_faces",
    "warnings",
    "review_summary",
    "faces",
    "confirmed_attendance",
    "eligible_roster_count",
    "audit_event_count"
  ],
  "properties": {
    "contract_version": { "type": "string", "const": "4B.1" },
    "session_id": { "type": "string", "minLength": 1 },
    "context": {
      "type": "object",
      "additionalProperties": false,
      "required": ["tournament_id", "match_id", "team_id", "age_group_id"],
      "properties": {
        "tournament_id": { "type": "string" },
        "match_id": { "type": "string" },
        "team_id": { "type": "string" },
        "age_group_id": { "type": "string" }
      }
    },
    "photo_ref": { "type": "string", "description": "Authorized opaque media reference; never a filesystem path." },
    "processed_at_utc": { "type": "string", "format": "date-time" },
    "processing_status": { "type": "string", "enum": ["processed", "not_detected", "invalid_image"] },
    "processing_reason_code": { "type": "string" },
    "used_fallback": { "type": "boolean" },
    "detected_faces": { "type": "integer", "minimum": 0 },
    "quality_approved_faces": { "type": "integer", "minimum": 0 },
    "successful_embeddings": { "type": "integer", "minimum": 0 },
    "failed_quality_faces": { "type": "integer", "minimum": 0 },
    "failed_embedding_faces": { "type": "integer", "minimum": 0 },
    "warnings": { "type": "array", "items": { "type": "string" } },
    "review_summary": {
      "type": "object",
      "additionalProperties": false,
      "required": [
        "total_detected_faces",
        "pending_review_count",
        "needs_clarification_count",
        "unresolved_count",
        "confirmed_attendance_count",
        "unrecognized_count",
        "unusable_count",
        "ready_for_final_submission"
      ],
      "properties": {
        "total_detected_faces": { "type": "integer", "minimum": 0 },
        "pending_review_count": { "type": "integer", "minimum": 0 },
        "needs_clarification_count": { "type": "integer", "minimum": 0 },
        "unresolved_count": { "type": "integer", "minimum": 0 },
        "confirmed_attendance_count": { "type": "integer", "minimum": 0 },
        "unrecognized_count": { "type": "integer", "minimum": 0 },
        "unusable_count": { "type": "integer", "minimum": 0 },
        "ready_for_final_submission": { "type": "boolean" }
      }
    },
    "faces": {
      "type": "array",
      "items": {
        "type": "object",
        "additionalProperties": false,
        "required": [
          "face_id",
          "face_index",
          "bbox",
          "face_crop_ref",
          "detection_confidence",
          "quality_status",
          "quality_reason_code",
          "embedding_status",
          "recognition_status",
          "reason_code",
          "assignment_status",
          "suggested_player_id",
          "suggested_display_name",
          "best_similarity",
          "second_best_similarity",
          "score_margin",
          "ambiguity",
          "candidates",
          "requires_referee_review",
          "review_state",
          "confirmed_player_id",
          "confirmed_display_name",
          "last_reviewed_by",
          "last_reviewed_at_utc",
          "last_comment"
        ],
        "properties": {
          "face_id": { "type": "string" },
          "face_index": { "type": "integer", "minimum": 0 },
          "bbox": { "type": "array", "items": { "type": "number" }, "minItems": 4, "maxItems": 4 },
          "face_crop_ref": { "type": ["string", "null"] },
          "detection_confidence": { "type": "number", "minimum": 0.0, "maximum": 1.0 },
          "quality_status": { "type": "string", "enum": ["passed", "failed"] },
          "quality_reason_code": { "type": "string" },
          "embedding_status": { "type": "string", "enum": ["ok", "skipped_quality_failed", "failed"] },
          "recognition_status": { "type": "string", "enum": ["verified_candidate", "unsure", "unrecognized"] },
          "reason_code": { "type": "string" },
          "assignment_status": { "type": "string" },
          "suggested_player_id": { "type": ["string", "null"] },
          "suggested_display_name": { "type": ["string", "null"] },
          "best_similarity": { "type": ["number", "null"] },
          "second_best_similarity": { "type": ["number", "null"] },
          "score_margin": { "type": ["number", "null"] },
          "ambiguity": {
            "type": "object",
            "additionalProperties": false,
            "required": ["is_ambiguous", "reason"],
            "properties": {
              "is_ambiguous": { "type": "boolean" },
              "reason": { "type": ["string", "null"] }
            }
          },
          "candidates": {
            "type": "array",
            "items": {
              "type": "object",
              "additionalProperties": false,
              "required": ["player_id", "cosine_similarity", "display_name"],
              "properties": {
                "player_id": { "type": "string" },
                "cosine_similarity": { "type": "number", "minimum": -1.0, "maximum": 1.0 },
                "display_name": { "type": ["string", "null"] }
              }
            }
          },
          "requires_referee_review": { "type": "boolean" },
          "review_state": {
            "type": "string",
            "enum": [
              "pending_review",
              "needs_clarification",
              "ai_candidate_accepted",
              "manually_assigned",
              "marked_unrecognized",
              "marked_unusable"
            ]
          },
          "confirmed_player_id": { "type": ["string", "null"] },
          "confirmed_display_name": { "type": ["string", "null"] },
          "last_reviewed_by": { "type": ["string", "null"] },
          "last_reviewed_at_utc": { "type": ["string", "null"], "format": "date-time" },
          "last_comment": { "type": ["string", "null"] }
        }
      }
    },
    "confirmed_attendance": { "type": "array" },
    "eligible_roster_count": { "type": "integer", "minimum": 0 },
    "audit_event_count": { "type": "integer", "minimum": 0 }
  }
}
```

## 3. Example Recognition Responses (Multiple Outcomes)

### Example A — Processed Group Photo (Mixed Verified Candidate, Competing, Unrecognized, Quality-Failed)

```json
{
  "contract_version": "4B.1",
  "session_id": "rec_abc123",
  "context": {
    "tournament_id": "tourn_spring_2026",
    "match_id": "match_012",
    "team_id": "team_u14_a",
    "age_group_id": "U14"
  },
  "photo_ref": "media://sessions/rec_abc123/photo",
  "processed_at_utc": "2026-12-30T15:30:00Z",
  "processing_status": "processed",
  "processing_reason_code": "ok",
  "used_fallback": false,
  "detected_faces": 4,
  "quality_approved_faces": 3,
  "successful_embeddings": 3,
  "failed_quality_faces": 1,
  "failed_embedding_faces": 0,
  "warnings": [
    "quality_failed_faces:1",
    "one_or_more_faces_require_clarification"
  ],
  "review_summary": {
    "total_detected_faces": 4,
    "pending_review_count": 1,
    "needs_clarification_count": 3,
    "unresolved_count": 4,
    "confirmed_attendance_count": 0,
    "unrecognized_count": 0,
    "unusable_count": 0,
    "ready_for_final_submission": false
  },
  "faces": [
    {
      "face_id": "rec_abc123:face_000",
      "face_index": 0,
      "bbox": [40.0, 50.0, 80.0, 100.0],
      "face_crop_ref": "media://sessions/rec_abc123/photo/faces/000",
      "detection_confidence": 0.96,
      "quality_status": "passed",
      "quality_reason_code": "ok",
      "embedding_status": "ok",
      "recognition_status": "verified_candidate",
      "reason_code": "experimental_threshold_met",
      "assignment_status": "assigned",
      "suggested_player_id": "syn_p1",
      "suggested_display_name": "Player One",
      "best_similarity": 0.91,
      "second_best_similarity": 0.42,
      "score_margin": 0.49,
      "ambiguity": { "is_ambiguous": false, "reason": null },
      "candidates": [
        { "player_id": "syn_p1", "cosine_similarity": 0.91, "display_name": "Player One" },
        { "player_id": "syn_p2", "cosine_similarity": 0.42, "display_name": "Player Two" }
      ],
      "requires_referee_review": true,
      "review_state": "pending_review",
      "confirmed_player_id": null,
      "confirmed_display_name": null,
      "last_reviewed_by": null,
      "last_reviewed_at_utc": null,
      "last_comment": null
    },
    {
      "face_id": "rec_abc123:face_001",
      "face_index": 1,
      "bbox": [180.0, 50.0, 80.0, 100.0],
      "face_crop_ref": "media://sessions/rec_abc123/photo/faces/001",
      "detection_confidence": 0.94,
      "quality_status": "passed",
      "quality_reason_code": "ok",
      "embedding_status": "ok",
      "recognition_status": "unsure",
      "reason_code": "competing_detections_for_player",
      "assignment_status": "unassigned_competing",
      "suggested_player_id": null,
      "suggested_display_name": null,
      "best_similarity": 0.87,
      "second_best_similarity": 0.85,
      "score_margin": 0.02,
      "ambiguity": { "is_ambiguous": true, "reason": "competing_detections_for_player" },
      "candidates": [
        { "player_id": "syn_p1", "cosine_similarity": 0.87, "display_name": "Player One" },
        { "player_id": "syn_p2", "cosine_similarity": 0.85, "display_name": "Player Two" }
      ],
      "requires_referee_review": true,
      "review_state": "needs_clarification",
      "confirmed_player_id": null,
      "confirmed_display_name": null,
      "last_reviewed_by": null,
      "last_reviewed_at_utc": null,
      "last_comment": null
    },
    {
      "face_id": "rec_abc123:face_002",
      "face_index": 2,
      "bbox": [320.0, 50.0, 80.0, 100.0],
      "face_crop_ref": "media://sessions/rec_abc123/photo/faces/002",
      "detection_confidence": 0.93,
      "quality_status": "passed",
      "quality_reason_code": "ok",
      "embedding_status": "ok",
      "recognition_status": "unrecognized",
      "reason_code": "no_candidate_above_threshold",
      "assignment_status": "unassigned",
      "suggested_player_id": null,
      "suggested_display_name": null,
      "best_similarity": 0.18,
      "second_best_similarity": null,
      "score_margin": null,
      "ambiguity": { "is_ambiguous": false, "reason": null },
      "candidates": [
        { "player_id": "syn_p3", "cosine_similarity": 0.18, "display_name": "Player Three" }
      ],
      "requires_referee_review": true,
      "review_state": "needs_clarification",
      "confirmed_player_id": null,
      "confirmed_display_name": null,
      "last_reviewed_by": null,
      "last_reviewed_at_utc": null,
      "last_comment": null
    },
    {
      "face_id": "rec_abc123:face_003",
      "face_index": 3,
      "bbox": [460.0, 70.0, 18.0, 22.0],
      "face_crop_ref": "media://sessions/rec_abc123/photo/faces/003",
      "detection_confidence": 0.91,
      "quality_status": "failed",
      "quality_reason_code": "face_too_small",
      "embedding_status": "skipped_quality_failed",
      "recognition_status": "unsure",
      "reason_code": "face_too_small",
      "assignment_status": "not_eligible",
      "suggested_player_id": null,
      "suggested_display_name": null,
      "best_similarity": null,
      "second_best_similarity": null,
      "score_margin": null,
      "ambiguity": { "is_ambiguous": true, "reason": "unusable_face:face_too_small" },
      "candidates": [],
      "requires_referee_review": true,
      "review_state": "needs_clarification",
      "confirmed_player_id": null,
      "confirmed_display_name": null,
      "last_reviewed_by": null,
      "last_reviewed_at_utc": null,
      "last_comment": null
    }
  ],
  "confirmed_attendance": [],
  "eligible_roster_count": 4,
  "audit_event_count": 0
}
```

### Example B — Zero Faces Detected (`not_detected`)

```json
{
  "contract_version": "4B.1",
  "session_id": "rec_zero01",
  "context": {
    "tournament_id": "tourn_spring_2026",
    "match_id": "match_012",
    "team_id": "team_u14_a",
    "age_group_id": "U14"
  },
  "photo_ref": "media://sessions/rec_zero01/photo",
  "processed_at_utc": "2026-12-30T15:35:00Z",
  "processing_status": "not_detected",
  "processing_reason_code": "no_face_detected",
  "used_fallback": true,
  "detected_faces": 0,
  "quality_approved_faces": 0,
  "successful_embeddings": 0,
  "failed_quality_faces": 0,
  "failed_embedding_faces": 0,
  "warnings": [
    "no_faces_detected_in_photo_does_not_imply_player_absence"
  ],
  "review_summary": {
    "total_detected_faces": 0,
    "pending_review_count": 0,
    "needs_clarification_count": 0,
    "unresolved_count": 0,
    "confirmed_attendance_count": 0,
    "unrecognized_count": 0,
    "unusable_count": 0,
    "ready_for_final_submission": false
  },
  "faces": [],
  "confirmed_attendance": [],
  "eligible_roster_count": 4,
  "audit_event_count": 0
}
```

## 4. Referee Action Payloads & Audit Events

### Referee Action Request Schema (`confirm_suggested_player` / `select_different_player` / `reopen_or_correct`)

```json
{
  "session_id": "rec_abc123",
  "face_id": "rec_abc123:face_000",
  "action": "reopen_or_correct",
  "referee_id": "ref_02",
  "selected_player_id": null,
  "comment": "Wrong twin identified; checking jersey #4"
}
```

```json
{
  "session_id": "rec_abc123",
  "face_id": "rec_abc123:face_000",
  "action": "select_different_player",
  "referee_id": "ref_02",
  "selected_player_id": "syn_p4",
  "comment": "Confirmed jersey #4 visually"
}
```

### Append-Only Audit Event Schema (`ReviewAuditEvent`)

Initial confirmation event (`is_correction = false`):

```json
{
  "audit_event_id": "aud_9f12c0a13b4e",
  "session_id": "rec_abc123",
  "face_id": "rec_abc123:face_000",
  "tournament_id": "tourn_spring_2026",
  "match_id": "match_012",
  "team_id": "team_u14_a",
  "age_group_id": "U14",
  "action": "confirm_suggested_player",
  "previous_review_state": "pending_review",
  "new_review_state": "ai_candidate_accepted",
  "previous_player_id": null,
  "new_player_id": "syn_p1",
  "referee_id": "ref_01",
  "timestamp_utc": "2026-12-30T15:31:00Z",
  "comment": null,
  "is_correction": false
}
```

Subsequent correction event (`is_correction = true`, zero embeddings stored):

```json
{
  "audit_event_id": "aud_3a7e19b044f2",
  "session_id": "rec_abc123",
  "face_id": "rec_abc123:face_000",
  "tournament_id": "tourn_spring_2026",
  "match_id": "match_012",
  "team_id": "team_u14_a",
  "age_group_id": "U14",
  "action": "select_different_player",
  "previous_review_state": "needs_clarification",
  "new_review_state": "manually_assigned",
  "previous_player_id": null,
  "new_player_id": "syn_p4",
  "referee_id": "ref_02",
  "timestamp_utc": "2026-12-30T15:34:10Z",
  "comment": "Confirmed jersey #4 visually",
  "is_correction": true
}
```
