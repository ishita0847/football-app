import '../core/network/paginated_response.dart';
import '../domain/models/models.dart';
import 'mock/mock_seed_data.dart';

/// Player registration, face enrolment, and duplicate alerts.
///
/// Endpoints:
/// - `POST /players`
/// - `POST /players/{id}/faces`
/// - `PATCH /players/{id}`
/// - `DELETE /players/{id}`
/// - `GET /duplicate-alerts`
abstract class PlayerService {
  /// `true` while backed by a local mock adapter instead of the live API.
  bool get isLocalMock;

  Future<Player> createPlayer(
    CreatePlayerRequest request, {
    String? idempotencyKey,
  });

  Future<FaceSampleSummary> uploadRegistrationFace({
    required String playerId,
    required String jpegFilePath,
    String? idempotencyKey,
  });

  Future<Player> updatePlayer({
    required String playerId,
    required UpdatePlayerRequest request,
  });

  Future<void> deletePlayer(String playerId);

  Future<PaginatedResponse<DuplicateAlert>> listDuplicateAlerts({
    int limit = 20,
    String? cursor,
  });
}

/// **[LOCAL MOCK ADAPTER]** — replace with `HttpPlayerService` once live
/// player/enrolment endpoints are deployed on Zoya's backend.
class MockPlayerService implements PlayerService {
  MockPlayerService({MockSeedData? seed}) : _seed = seed ?? MockSeedData();

  final MockSeedData _seed;

  @override
  bool get isLocalMock => true;

  @override
  Future<Player> createPlayer(
    CreatePlayerRequest request, {
    String? idempotencyKey,
  }) async {
    await Future<void>.delayed(const Duration(milliseconds: 250));
    final now = DateTime.now().toUtc();
    final player = Player(
      id: 'mock-player-${now.microsecondsSinceEpoch}',
      teamId: request.teamId,
      crsId: request.crsId.trim(),
      fullName: request.fullName.trim(),
      jerseyNumber: request.jerseyNumber,
      status: 'active',
      faceSampleCount: 0,
      createdAt: now,
      updatedAt: now,
    );
    _seed.players.add(player);
    return player;
  }

  @override
  Future<FaceSampleSummary> uploadRegistrationFace({
    required String playerId,
    required String jpegFilePath,
    String? idempotencyKey,
  }) async {
    await Future<void>.delayed(const Duration(milliseconds: 400));
    final now = DateTime.now().toUtc();
    final index = _seed.players.indexWhere((p) => p.id == playerId);
    if (index >= 0) {
      final current = _seed.players[index];
      _seed.players[index] = Player(
        id: current.id,
        teamId: current.teamId,
        crsId: current.crsId,
        fullName: current.fullName,
        jerseyNumber: current.jerseyNumber,
        status: current.status,
        faceSampleCount: (current.faceSampleCount + 1).clamp(0, 3),
        createdAt: current.createdAt,
        updatedAt: now,
      );
    }
    return FaceSampleSummary(
      id: 'mock-sample-${now.microsecondsSinceEpoch}',
      playerId: playerId,
      qualityScore: 0.91,
      modelName: 'SFace',
      modelVersion: 'mock-v0.1',
      createdAt: now,
    );
  }

  @override
  Future<Player> updatePlayer({
    required String playerId,
    required UpdatePlayerRequest request,
  }) async {
    await Future<void>.delayed(const Duration(milliseconds: 200));
    final index = _seed.players.indexWhere((p) => p.id == playerId);
    if (index < 0) {
      throw StateError('Player not found in mock store');
    }
    final current = _seed.players[index];
    final updated = Player(
      id: current.id,
      teamId: current.teamId,
      crsId: current.crsId,
      fullName: request.fullName ?? current.fullName,
      jerseyNumber: request.jerseyNumber ?? current.jerseyNumber,
      status: request.status ?? current.status,
      faceSampleCount: current.faceSampleCount,
      createdAt: current.createdAt,
      updatedAt: DateTime.now().toUtc(),
    );
    _seed.players[index] = updated;
    return updated;
  }

  @override
  Future<void> deletePlayer(String playerId) async {
    await Future<void>.delayed(const Duration(milliseconds: 200));
    _seed.players.removeWhere((p) => p.id == playerId);
  }

  @override
  Future<PaginatedResponse<DuplicateAlert>> listDuplicateAlerts({
    int limit = 20,
    String? cursor,
  }) async {
    await Future<void>.delayed(const Duration(milliseconds: 200));
    return PaginatedResponse<DuplicateAlert>(
      items: List.unmodifiable(_seed.duplicateAlerts),
      nextCursor: null,
    );
  }
}
