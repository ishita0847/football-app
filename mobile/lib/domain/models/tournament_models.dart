import '../enums/app_enums.dart';

class Tournament {
  const Tournament({
    required this.id,
    required this.name,
    required this.startDate,
    required this.endDate,
    required this.status,
    this.createdAt,
  });

  final String id;
  final String name;

  /// ISO calendar date string (`YYYY-MM-DD`).
  final String startDate;

  /// ISO calendar date string (`YYYY-MM-DD`).
  final String endDate;

  final String status;
  final DateTime? createdAt;

  factory Tournament.fromJson(Map<String, dynamic> json) {
    final rawCreatedAt = json['created_at'];
    return Tournament(
      id: json['id'] as String,
      name: json['name'] as String,
      startDate: json['start_date'] as String,
      endDate: json['end_date'] as String,
      status: json['status'] as String? ?? 'active',
      createdAt: rawCreatedAt is String && rawCreatedAt.isNotEmpty
          ? DateTime.tryParse(rawCreatedAt)?.toUtc()
          : null,
    );
  }

  Map<String, dynamic> toJson() => {
        'id': id,
        'name': name,
        'start_date': startDate,
        'end_date': endDate,
        'status': status,
        if (createdAt != null)
          'created_at': createdAt!.toUtc().toIso8601String(),
      };
}

/// Team record matching Zoya's draft v0.1 schema:
/// ```json
/// {
///   "id": "tm-1",
///   "tournament_id": "t-1",
///   "name": "Lions",
///   "age_group": "U15",
///   "player_count": 20,
///   "photos_completed": 16,
///   "logo_url": null
/// }
/// ```
class Team {
  const Team({
    required this.id,
    required this.tournamentId,
    required this.name,
    required this.ageGroup,
    required this.playerCount,
    required this.photosCompleted,
    this.logoUrl,
    this.createdAt,
  });

  final String id;
  final String tournamentId;
  final String name;
  final AgeGroup ageGroup;
  final int playerCount;
  final int photosCompleted;
  final String? logoUrl;
  final DateTime? createdAt;

  /// Progress fraction for `photos_completed / player_count` (safe when 0).
  double get photoCompletionRatio =>
      playerCount <= 0 ? 0.0 : (photosCompleted / playerCount).clamp(0.0, 1.0);

  /// Label formatted as `photos_completed/player_count` (e.g., `16/20`).
  String get photoProgressLabel => '$photosCompleted/$playerCount';

  bool get hasAllPhotos => playerCount > 0 && photosCompleted >= playerCount;

  factory Team.fromJson(Map<String, dynamic> json) {
    final rawCreatedAt = json['created_at'];
    return Team(
      id: json['id'] as String,
      tournamentId: json['tournament_id'] as String,
      name: json['name'] as String,
      ageGroup: AgeGroup.fromJson(json['age_group'] as String?),
      playerCount: (json['player_count'] as num?)?.toInt() ?? 0,
      photosCompleted: (json['photos_completed'] as num?)?.toInt() ?? 0,
      logoUrl: json['logo_url'] as String?,
      createdAt: rawCreatedAt is String && rawCreatedAt.isNotEmpty
          ? DateTime.tryParse(rawCreatedAt)?.toUtc()
          : null,
    );
  }

  Map<String, dynamic> toJson() => {
        'id': id,
        'tournament_id': tournamentId,
        'name': name,
        'age_group': ageGroup.apiValue,
        'player_count': playerCount,
        'photos_completed': photosCompleted,
        'logo_url': logoUrl,
        if (createdAt != null)
          'created_at': createdAt!.toUtc().toIso8601String(),
      };
}

class CreateTournamentRequest {
  const CreateTournamentRequest({
    required this.name,
    required this.startDate,
    required this.endDate,
  });

  final String name;
  final String startDate; // YYYY-MM-DD
  final String endDate; // YYYY-MM-DD

  Map<String, dynamic> toJson() => {
        'name': name,
        'start_date': startDate,
        'end_date': endDate,
      };
}

class CreateTeamRequest {
  const CreateTeamRequest({
    required this.tournamentId,
    required this.name,
    required this.ageGroup,
    this.logoUrl,
  });

  final String tournamentId;
  final String name;
  final AgeGroup ageGroup;
  final String? logoUrl;

  Map<String, dynamic> toJson() => {
        'tournament_id': tournamentId,
        'name': name,
        'age_group': ageGroup.apiValue,
        if (logoUrl != null && logoUrl!.isNotEmpty) 'logo_url': logoUrl,
      };
}

/// Request & 200 response payload for `PUT /teams/{id}/staff`:
/// ```json
/// { "user_ids": ["u-1", "u-2"] }
/// ```
class TeamStaffAssignment {
  const TeamStaffAssignment({
    required this.userIds,
  });

  final List<String> userIds;

  factory TeamStaffAssignment.fromJson(Map<String, dynamic> json) {
    final raw = json['user_ids'] as List<dynamic>? ?? const [];
    return TeamStaffAssignment(
      userIds: raw.map((e) => e.toString()).toList(),
    );
  }

  Map<String, dynamic> toJson() => {
        'user_ids': userIds,
      };
}
