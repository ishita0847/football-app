import '../core/network/api_client.dart';
import '../core/network/paginated_response.dart';
import '../domain/models/models.dart';

/// Admin, user/staff, tournament, team, and roster endpoints (draft v0.1).
///
/// Endpoints:
/// - `GET /users` (Admin)
/// - `POST /users` (Admin)
/// - `PUT /teams/{id}/staff` (Admin) — `{"user_ids": [...]}`
/// - `GET /tournaments` (All), `POST /tournaments` (Admin)
/// - `GET /teams` (All), `POST /teams` (Admin)
/// - `GET /teams/{id}/players` (Admin, Registrar, Referee)
abstract class AdminService {
  Future<PaginatedResponse<User>> listUsers({
    int limit = 20,
    String? cursor,
  });

  Future<User> createUser(
    CreateUserRequest request, {
    String? idempotencyKey,
  });

  Future<PaginatedResponse<Tournament>> listTournaments({
    int limit = 20,
    String? cursor,
  });

  Future<Tournament> createTournament(
    CreateTournamentRequest request, {
    String? idempotencyKey,
  });

  Future<PaginatedResponse<Team>> listTeams({
    String? tournamentId,
    int limit = 20,
    String? cursor,
  });

  Future<Team> createTeam(
    CreateTeamRequest request, {
    String? idempotencyKey,
  });

  Future<TeamStaffAssignment> assignTeamStaff({
    required String teamId,
    required TeamStaffAssignment assignment,
  });

  Future<PaginatedResponse<Player>> listTeamPlayers({
    required String teamId,
    int limit = 20,
    String? cursor,
  });
}

/// Real HTTP implementation targeting Zoya's `/api/v1` FastAPI backend.
class HttpAdminService implements AdminService {
  const HttpAdminService({required ApiClient client}) : _client = client;

  final ApiClient _client;

  @override
  Future<PaginatedResponse<User>> listUsers({
    int limit = 20,
    String? cursor,
  }) async {
    final response = await _client.get(
      '/users',
      queryParameters: buildPaginationQuery(limit: limit, cursor: cursor),
    );
    return PaginatedResponse.fromJson(
      Map<String, dynamic>.from(response.data as Map),
      User.fromJson,
    );
  }

  @override
  Future<User> createUser(
    CreateUserRequest request, {
    String? idempotencyKey,
  }) async {
    final response = await _client.post(
      '/users',
      data: request.toJson(),
      idempotencyKey: idempotencyKey,
    );
    return User.fromJson(Map<String, dynamic>.from(response.data as Map));
  }

  @override
  Future<PaginatedResponse<Tournament>> listTournaments({
    int limit = 20,
    String? cursor,
  }) async {
    final response = await _client.get(
      '/tournaments',
      queryParameters: buildPaginationQuery(limit: limit, cursor: cursor),
    );
    return PaginatedResponse.fromJson(
      Map<String, dynamic>.from(response.data as Map),
      Tournament.fromJson,
    );
  }

  @override
  Future<Tournament> createTournament(
    CreateTournamentRequest request, {
    String? idempotencyKey,
  }) async {
    final response = await _client.post(
      '/tournaments',
      data: request.toJson(),
      idempotencyKey: idempotencyKey,
    );
    return Tournament.fromJson(Map<String, dynamic>.from(response.data as Map));
  }

  @override
  Future<PaginatedResponse<Team>> listTeams({
    String? tournamentId,
    int limit = 20,
    String? cursor,
  }) async {
    final response = await _client.get(
      '/teams',
      queryParameters: buildPaginationQuery(
        limit: limit,
        cursor: cursor,
        extra: {
          if (tournamentId != null && tournamentId.isNotEmpty)
            'tournament_id': tournamentId,
        },
      ),
    );
    return PaginatedResponse.fromJson(
      Map<String, dynamic>.from(response.data as Map),
      Team.fromJson,
    );
  }

  @override
  Future<Team> createTeam(
    CreateTeamRequest request, {
    String? idempotencyKey,
  }) async {
    final response = await _client.post(
      '/teams',
      data: request.toJson(),
      idempotencyKey: idempotencyKey,
    );
    return Team.fromJson(Map<String, dynamic>.from(response.data as Map));
  }

  @override
  Future<TeamStaffAssignment> assignTeamStaff({
    required String teamId,
    required TeamStaffAssignment assignment,
  }) async {
    final response = await _client.put(
      '/teams/$teamId/staff',
      data: assignment.toJson(),
    );
    return TeamStaffAssignment.fromJson(
      Map<String, dynamic>.from(response.data as Map),
    );
  }

  @override
  Future<PaginatedResponse<Player>> listTeamPlayers({
    required String teamId,
    int limit = 20,
    String? cursor,
  }) async {
    final response = await _client.get(
      '/teams/$teamId/players',
      queryParameters: buildPaginationQuery(limit: limit, cursor: cursor),
    );
    return PaginatedResponse.fromJson(
      Map<String, dynamic>.from(response.data as Map),
      Player.fromJson,
    );
  }
}
