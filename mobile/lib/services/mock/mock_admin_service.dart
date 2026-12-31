import '../../core/network/paginated_response.dart';
import '../../domain/models/models.dart';
import '../admin_service.dart';
import 'mock_seed_data.dart';

/// **[LOCAL MOCK ADAPTER]** for users, tournaments, teams, staff, and roster.
class MockAdminService implements AdminService {
  MockAdminService({MockSeedData? seed}) : _seed = seed ?? MockSeedData();

  final MockSeedData _seed;
  final Map<String, List<String>> _teamStaff = {};

  @override
  Future<PaginatedResponse<User>> listUsers({
    int limit = 20,
    String? cursor,
  }) async {
    await Future<void>.delayed(const Duration(milliseconds: 180));
    return PaginatedResponse<User>(
      items: List.unmodifiable(_seed.users),
      nextCursor: null,
    );
  }

  @override
  Future<User> createUser(
    CreateUserRequest request, {
    String? idempotencyKey,
  }) async {
    await Future<void>.delayed(const Duration(milliseconds: 200));
    final user = User(
      id: 'mock-user-${DateTime.now().microsecondsSinceEpoch}',
      name: request.name,
      email: request.email,
      role: request.role,
      status: 'active',
      createdAt: DateTime.now().toUtc(),
    );
    _seed.users.add(user);
    return user;
  }

  @override
  Future<PaginatedResponse<Tournament>> listTournaments({
    int limit = 20,
    String? cursor,
  }) async {
    await Future<void>.delayed(const Duration(milliseconds: 180));
    return PaginatedResponse<Tournament>(
      items: List.unmodifiable(_seed.tournaments),
      nextCursor: null,
    );
  }

  @override
  Future<Tournament> createTournament(
    CreateTournamentRequest request, {
    String? idempotencyKey,
  }) async {
    await Future<void>.delayed(const Duration(milliseconds: 250));
    final tournament = Tournament(
      id: 'mock-tournament-${DateTime.now().microsecondsSinceEpoch}',
      name: request.name,
      startDate: request.startDate,
      endDate: request.endDate,
      status: 'active',
      createdAt: DateTime.now().toUtc(),
    );
    _seed.tournaments.add(tournament);
    return tournament;
  }

  @override
  Future<PaginatedResponse<Team>> listTeams({
    String? tournamentId,
    int limit = 20,
    String? cursor,
  }) async {
    await Future<void>.delayed(const Duration(milliseconds: 180));
    final items = tournamentId == null
        ? _seed.teams
        : _seed.teams.where((t) => t.tournamentId == tournamentId).toList();
    return PaginatedResponse<Team>(
      items: List.unmodifiable(items),
      nextCursor: null,
    );
  }

  @override
  Future<Team> createTeam(
    CreateTeamRequest request, {
    String? idempotencyKey,
  }) async {
    await Future<void>.delayed(const Duration(milliseconds: 250));
    final team = Team(
      id: 'mock-team-${DateTime.now().microsecondsSinceEpoch}',
      tournamentId: request.tournamentId,
      name: request.name,
      ageGroup: request.ageGroup,
      playerCount: 0,
      photosCompleted: 0,
      logoUrl: request.logoUrl,
      createdAt: DateTime.now().toUtc(),
    );
    _seed.teams.add(team);
    return team;
  }

  @override
  Future<TeamStaffAssignment> assignTeamStaff({
    required String teamId,
    required TeamStaffAssignment assignment,
  }) async {
    await Future<void>.delayed(const Duration(milliseconds: 180));
    final ids = List<String>.from(assignment.userIds);
    _teamStaff[teamId] = ids;
    return TeamStaffAssignment(userIds: ids);
  }

  @override
  Future<PaginatedResponse<Player>> listTeamPlayers({
    required String teamId,
    int limit = 20,
    String? cursor,
  }) async {
    await Future<void>.delayed(const Duration(milliseconds: 180));
    final items = _seed.players.where((p) => p.teamId == teamId).toList();
    return PaginatedResponse<Player>(
      items: List.unmodifiable(items),
      nextCursor: null,
    );
  }
}
