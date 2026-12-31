/// Player record matching Zoya's draft v0.1 roster item schema.
///
/// Unknown fields from the backend (for example legacy `consent_status`) are
/// silently ignored during JSON parsing.
class Player {
  const Player({
    required this.id,
    required this.teamId,
    required this.crsId,
    required this.fullName,
    this.jerseyNumber,
    required this.status,
    required this.faceSampleCount,
    this.createdAt,
    this.updatedAt,
  });

  final String id;
  final String teamId;

  /// Required unique player registry identifier (e.g., `PL0000000001`).
  final String crsId;

  final String fullName;
  final int? jerseyNumber;
  final String status;
  final int faceSampleCount;
  final DateTime? createdAt;
  final DateTime? updatedAt;

  bool get hasRegistrationPhoto => faceSampleCount > 0;

  factory Player.fromJson(Map<String, dynamic> json) {
    final rawCreatedAt = json['created_at'];
    final rawUpdatedAt = json['updated_at'];

    return Player(
      id: json['id'] as String,
      teamId: json['team_id'] as String,
      crsId: json['crs_id'] as String,
      fullName: json['full_name'] as String,
      jerseyNumber: (json['jersey_number'] as num?)?.toInt(),
      status: json['status'] as String? ?? 'active',
      faceSampleCount: (json['face_sample_count'] as num?)?.toInt() ?? 0,
      createdAt: rawCreatedAt is String && rawCreatedAt.isNotEmpty
          ? DateTime.tryParse(rawCreatedAt)?.toUtc()
          : null,
      updatedAt: rawUpdatedAt is String && rawUpdatedAt.isNotEmpty
          ? DateTime.tryParse(rawUpdatedAt)?.toUtc()
          : null,
    );
  }

  Map<String, dynamic> toJson() => {
        'id': id,
        'team_id': teamId,
        'crs_id': crsId,
        'full_name': fullName,
        'jersey_number': jerseyNumber,
        'status': status,
        'face_sample_count': faceSampleCount,
        if (createdAt != null)
          'created_at': createdAt!.toUtc().toIso8601String(),
        if (updatedAt != null)
          'updated_at': updatedAt!.toUtc().toIso8601String(),
      };
}

class CreatePlayerRequest {
  const CreatePlayerRequest({
    required this.teamId,
    required this.crsId,
    required this.fullName,
    this.jerseyNumber,
  });

  final String teamId;
  final String crsId;
  final String fullName;
  final int? jerseyNumber;

  Map<String, dynamic> toJson() => {
        'team_id': teamId,
        'crs_id': crsId,
        'full_name': fullName,
        if (jerseyNumber != null) 'jersey_number': jerseyNumber,
      };
}

class UpdatePlayerRequest {
  const UpdatePlayerRequest({
    this.fullName,
    this.jerseyNumber,
    this.status,
  });

  final String? fullName;
  final int? jerseyNumber;
  final String? status;

  Map<String, dynamic> toJson() => {
        if (fullName != null) 'full_name': fullName,
        if (jerseyNumber != null) 'jersey_number': jerseyNumber,
        if (status != null) 'status': status,
      };
}

class FaceSampleSummary {
  const FaceSampleSummary({
    required this.id,
    required this.playerId,
    required this.qualityScore,
    required this.modelName,
    required this.modelVersion,
    required this.createdAt,
  });

  final String id;
  final String playerId;
  final double qualityScore;
  final String modelName;
  final String modelVersion;
  final DateTime createdAt;

  factory FaceSampleSummary.fromJson(Map<String, dynamic> json) {
    return FaceSampleSummary(
      id: json['id'] as String,
      playerId: json['player_id'] as String,
      qualityScore: (json['quality_score'] as num).toDouble(),
      modelName: json['model_name'] as String? ?? 'SFace',
      modelVersion: json['model_version'] as String? ?? 'v1',
      createdAt: DateTime.parse(json['created_at'] as String).toUtc(),
    );
  }
}

class DuplicateAlert {
  const DuplicateAlert({
    required this.id,
    required this.tournamentId,
    required this.playerId,
    required this.playerCrsId,
    required this.matchedPlayerId,
    required this.matchedPlayerCrsId,
    required this.similarityScore,
    required this.status,
    required this.createdAt,
  });

  final String id;
  final String tournamentId;
  final String playerId;
  final String playerCrsId;
  final String matchedPlayerId;
  final String matchedPlayerCrsId;
  final double similarityScore;
  final String status;
  final DateTime createdAt;

  factory DuplicateAlert.fromJson(Map<String, dynamic> json) {
    return DuplicateAlert(
      id: json['id'] as String,
      tournamentId: json['tournament_id'] as String,
      playerId: json['player_id'] as String,
      playerCrsId: json['player_crs_id'] as String,
      matchedPlayerId: json['matched_player_id'] as String,
      matchedPlayerCrsId: json['matched_player_crs_id'] as String,
      similarityScore: (json['similarity_score'] as num).toDouble(),
      status: json['status'] as String? ?? 'pending',
      createdAt: DateTime.parse(json['created_at'] as String).toUtc(),
    );
  }
}
