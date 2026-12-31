import '../enums/app_enums.dart';

/// Bounding box in pixels **after EXIF rotation** (`x`, `y`, `width`, `height`).
class FaceBox {
  const FaceBox({
    required this.x,
    required this.y,
    required this.width,
    required this.height,
  });

  final int x;
  final int y;
  final int width;
  final int height;

  factory FaceBox.fromJson(Map<String, dynamic> json) {
    return FaceBox(
      x: (json['x'] as num).toInt(),
      y: (json['y'] as num).toInt(),
      width: (json['width'] as num).toInt(),
      height: (json['height'] as num).toInt(),
    );
  }

  Map<String, dynamic> toJson() => {
        'x': x,
        'y': y,
        'width': width,
        'height': height,
      };
}

class RunPhotoSummary {
  const RunPhotoSummary({
    required this.photoId,
    required this.width,
    required this.height,
    required this.detectedFaceCount,
  });

  final String photoId;
  final int width;
  final int height;
  final int detectedFaceCount;

  factory RunPhotoSummary.fromJson(Map<String, dynamic> json) {
    return RunPhotoSummary(
      photoId: json['photo_id'] as String,
      width: (json['width'] as num?)?.toInt() ?? 0,
      height: (json['height'] as num?)?.toInt() ?? 0,
      detectedFaceCount: (json['detected_face_count'] as num?)?.toInt() ?? 0,
    );
  }
}

class VerificationRun {
  const VerificationRun({
    required this.id,
    required this.teamId,
    required this.teamName,
    required this.ageGroup,
    required this.refereeId,
    required this.status,
    required this.createdAt,
    this.processingStartedAt,
    this.processingCompletedAt,
    this.finalizedAt,
    this.detectedFaceCount = 0,
    this.verifiedCandidateCount = 0,
    this.unsureCount = 0,
    this.unrecognizedCount = 0,
    this.notDetectedCount = 0,
    this.unresolvedCount = 0,
    this.detectorName,
    this.recognizerName,
    this.matchThreshold,
    this.unsureThreshold,
    this.failureReason,
    this.photos = const [],
  });

  final String id;
  final String teamId;
  final String teamName;
  final AgeGroup ageGroup;
  final String refereeId;
  final RunStatus status;
  final DateTime createdAt;
  final DateTime? processingStartedAt;
  final DateTime? processingCompletedAt;
  final DateTime? finalizedAt;
  final int detectedFaceCount;
  final int verifiedCandidateCount;
  final int unsureCount;
  final int unrecognizedCount;
  final int notDetectedCount;
  final int unresolvedCount;
  final String? detectorName;
  final String? recognizerName;
  final double? matchThreshold;
  final double? unsureThreshold;
  final String? failureReason;
  final List<RunPhotoSummary> photos;

  bool get canFinalize =>
      status == RunStatus.reviewRequired && unresolvedCount == 0;

  factory VerificationRun.fromJson(Map<String, dynamic> json) {
    final rawPhotos = json['photos'] as List<dynamic>? ?? const [];
    return VerificationRun(
      id: json['id'] as String,
      teamId: json['team_id'] as String,
      teamName: json['team_name'] as String? ?? 'Team',
      ageGroup: json['age_group'] != null
          ? AgeGroup.fromJson(json['age_group'] as String)
          : AgeGroup.u17,
      refereeId: json['referee_id'] as String? ?? '',
      status: RunStatus.fromJson(json['status'] as String?),
      createdAt: DateTime.parse(json['created_at'] as String).toUtc(),
      processingStartedAt: _parseOptionalUtc(json['processing_started_at']),
      processingCompletedAt: _parseOptionalUtc(json['processing_completed_at']),
      finalizedAt: _parseOptionalUtc(json['finalized_at']),
      detectedFaceCount: (json['detected_face_count'] as num?)?.toInt() ?? 0,
      verifiedCandidateCount:
          (json['verified_candidate_count'] as num?)?.toInt() ?? 0,
      unsureCount: (json['unsure_count'] as num?)?.toInt() ?? 0,
      unrecognizedCount: (json['unrecognized_count'] as num?)?.toInt() ?? 0,
      notDetectedCount: (json['not_detected_count'] as num?)?.toInt() ?? 0,
      unresolvedCount: (json['unresolved_count'] as num?)?.toInt() ?? 0,
      detectorName: json['detector_name'] as String?,
      recognizerName: json['recognizer_name'] as String?,
      matchThreshold: (json['match_threshold'] as num?)?.toDouble(),
      unsureThreshold: (json['unsure_threshold'] as num?)?.toDouble(),
      failureReason: json['failure_reason'] as String?,
      photos: rawPhotos
          .map((e) => RunPhotoSummary.fromJson(Map<String, dynamic>.from(e as Map)))
          .toList(),
    );
  }
}

/// Face-level result returned by `GET /verifications/{id}/faces`.
///
/// Clearly separates AI suggestion fields (`suggestedPlayerId`,
/// `recognitionStatus`, `similarityScore`) from referee decisions
/// (`reviewStatus`, `confirmedPlayerId`, `overridePlayerId`, `overrideReason`).
class VerificationFace {
  const VerificationFace({
    required this.faceId,
    required this.photoId,
    required this.box,
    required this.qualityScore,
    required this.recognitionStatus,
    required this.reviewStatus,
    this.suggestedPlayerId,
    this.suggestedPlayerName,
    this.suggestedPlayerCrsId,
    this.similarityScore,
    this.confirmedPlayerId,
    this.overridePlayerId,
    this.overrideReason,
    this.crossTeamFlag = false,
    this.reviewedBy,
    this.reviewedAt,
  });

  final String faceId;
  final String photoId;
  final FaceBox box;
  final double qualityScore;
  final RecognitionStatus recognitionStatus;
  final ReviewStatus reviewStatus;
  final String? suggestedPlayerId;
  final String? suggestedPlayerName;
  final String? suggestedPlayerCrsId;
  final double? similarityScore;
  final String? confirmedPlayerId;
  final String? overridePlayerId;
  final String? overrideReason;
  final bool crossTeamFlag;
  final String? reviewedBy;
  final DateTime? reviewedAt;

  factory VerificationFace.fromJson(Map<String, dynamic> json) {
    return VerificationFace(
      faceId: json['face_id'] as String,
      photoId: json['photo_id'] as String,
      box: FaceBox.fromJson(Map<String, dynamic>.from(json['box'] as Map)),
      qualityScore: (json['quality_score'] as num?)?.toDouble() ?? 0.0,
      recognitionStatus:
          RecognitionStatus.fromJson(json['recognition_status'] as String?),
      reviewStatus: ReviewStatus.fromJson(json['review_status'] as String?),
      suggestedPlayerId: json['suggested_player_id'] as String?,
      suggestedPlayerName: json['suggested_player_name'] as String?,
      suggestedPlayerCrsId: json['suggested_player_crs_id'] as String?,
      similarityScore: (json['similarity_score'] as num?)?.toDouble(),
      confirmedPlayerId: json['confirmed_player_id'] as String?,
      overridePlayerId: json['override_player_id'] as String?,
      overrideReason: json['override_reason'] as String?,
      crossTeamFlag: json['cross_team_flag'] as bool? ?? false,
      reviewedBy: json['reviewed_by'] as String?,
      reviewedAt: _parseOptionalUtc(json['reviewed_at']),
    );
  }
}

/// Attendance row for a roster player in a verification run.
class AttendanceRecord {
  const AttendanceRecord({
    required this.playerId,
    required this.crsId,
    required this.playerName,
    required this.detectionStatus,
    required this.attendanceStatus,
    this.method,
    this.reason,
    this.confirmedBy,
    this.confirmedAt,
    this.finalizedAt,
  });

  final String playerId;
  final String crsId;
  final String playerName;

  /// `not_detected` NEVER means absent.
  final DetectionStatus detectionStatus;

  final AttendanceStatus attendanceStatus;
  final AttendanceMethod? method;
  final String? reason;
  final String? confirmedBy;
  final DateTime? confirmedAt;
  final DateTime? finalizedAt;

  factory AttendanceRecord.fromJson(Map<String, dynamic> json) {
    return AttendanceRecord(
      playerId: json['player_id'] as String,
      crsId: json['crs_id'] as String? ?? '',
      playerName: json['player_name'] as String? ?? 'Player',
      detectionStatus:
          DetectionStatus.fromJson(json['detection_status'] as String?),
      attendanceStatus:
          AttendanceStatus.fromJson(json['status'] as String?),
      method: json['method'] != null
          ? AttendanceMethod.fromJson(json['method'] as String)
          : null,
      reason: json['reason'] as String?,
      confirmedBy: json['confirmed_by'] as String?,
      confirmedAt: _parseOptionalUtc(json['confirmed_at']),
      finalizedAt: _parseOptionalUtc(json['finalized_at']),
    );
  }
}

DateTime? _parseOptionalUtc(dynamic raw) {
  if (raw == null || raw is! String || raw.isEmpty) {
    return null;
  }
  return DateTime.tryParse(raw)?.toUtc();
}
