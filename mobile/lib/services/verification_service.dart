import 'dart:typed_data';

import '../core/network/paginated_response.dart';
import '../domain/models/models.dart';
import 'mock/mock_seed_data.dart';

/// Verification runs, face review, attendance overrides, finalization & history.
///
/// Endpoints:
/// - `POST /teams/{id}/verifications` (HTTP `202 Accepted`)
/// - `GET /verifications`
/// - `GET /verifications/{id}`
/// - `GET /verifications/{id}/faces`
/// - `GET /verifications/{id}/photos/{photo_id}`
/// - `PATCH /verifications/{id}/faces/{face_id}`
/// - `PATCH /verifications/{id}/attendance/{player_id}`
/// - `POST /verifications/{id}/finalize`
/// - `GET /verifications/{id}/attendance`
abstract class VerificationService {
  /// `true` while backed by a local mock adapter instead of the live API.
  bool get isLocalMock;

  /// Submits one or more full-resolution JPEG group photos (`202 Accepted`).
  Future<VerificationRun> createVerificationRun({
    required String teamId,
    required List<String> jpegFilePaths,
    String? idempotencyKey,
  });

  Future<PaginatedResponse<VerificationRun>> listVerifications({
    int limit = 20,
    String? cursor,
  });

  Future<VerificationRun> getVerification(String runId);

  Future<PaginatedResponse<VerificationFace>> listVerificationFaces({
    required String runId,
    int limit = 50,
    String? cursor,
  });

  /// Downloads private run photo bytes for authenticated display only.
  /// Never log or persist these bytes beyond temporary display.
  Future<Uint8List?> getVerificationPhotoBytes({
    required String runId,
    required String photoId,
  });

  Future<VerificationFace> reviewFace({
    required String runId,
    required String faceId,
    required ReviewStatus reviewStatus,
    String? playerId,
    String? reason,
  });

  Future<AttendanceRecord> updateAttendance({
    required String runId,
    required String playerId,
    required AttendanceStatus status,
    required AttendanceMethod method,
    String? reason,
  });

  Future<VerificationRun> finalizeRun({
    required String runId,
    String? idempotencyKey,
  });

  Future<PaginatedResponse<AttendanceRecord>> getRunAttendance({
    required String runId,
    int limit = 50,
    String? cursor,
  });
}

/// **[LOCAL MOCK ADAPTER]** — replace with `HttpVerificationService` once
/// Zoya's verification endpoints are live.
///
/// Simulates the `processing` → `review_required` transition so the 3-second
/// polling screen can be exercised end-to-end right now.
class MockVerificationService implements VerificationService {
  MockVerificationService({MockSeedData? seed}) : _seed = seed ?? MockSeedData();

  final MockSeedData _seed;
  final Map<String, int> _pollCounts = {};

  @override
  bool get isLocalMock => true;

  @override
  Future<VerificationRun> createVerificationRun({
    required String teamId,
    required List<String> jpegFilePaths,
    String? idempotencyKey,
  }) async {
    await Future<void>.delayed(const Duration(milliseconds: 300));
    final team = _seed.teams.firstWhere(
      (t) => t.id == teamId,
      orElse: () => _seed.teams.first,
    );
    final runId = 'mock-run-${DateTime.now().microsecondsSinceEpoch}';
    final run = VerificationRun(
      id: runId,
      teamId: team.id,
      teamName: team.name,
      ageGroup: team.ageGroup,
      refereeId: 'mock-referee-01',
      status: RunStatus.processing,
      createdAt: DateTime.now().toUtc(),
      processingStartedAt: DateTime.now().toUtc(),
      detectorName: 'YuNet (mock)',
      recognizerName: 'SFace (mock)',
    );
    _pollCounts[runId] = 0;
    _seed.runs.insert(0, run);
    return run;
  }

  @override
  Future<PaginatedResponse<VerificationRun>> listVerifications({
    int limit = 20,
    String? cursor,
  }) async {
    await Future<void>.delayed(const Duration(milliseconds: 200));
    return PaginatedResponse<VerificationRun>(
      items: List.unmodifiable(_seed.runs),
      nextCursor: null,
    );
  }

  @override
  Future<VerificationRun> getVerification(String runId) async {
    await Future<void>.delayed(const Duration(milliseconds: 200));
    final index = _seed.runs.indexWhere((r) => r.id == runId);
    if (index < 0) {
      return _seed.runs.first;
    }

    final current = _seed.runs[index];
    if (current.status == RunStatus.processing) {
      final polls = (_pollCounts[runId] ?? 0) + 1;
      _pollCounts[runId] = polls;
      // Transition from processing -> review_required on the 2nd poll (~6s).
      if (polls >= 2) {
        final completed = VerificationRun(
          id: current.id,
          teamId: current.teamId,
          teamName: current.teamName,
          ageGroup: current.ageGroup,
          refereeId: current.refereeId,
          status: RunStatus.reviewRequired,
          createdAt: current.createdAt,
          processingStartedAt: current.processingStartedAt,
          processingCompletedAt: DateTime.now().toUtc(),
          detectedFaceCount: 4,
          verifiedCandidateCount: 2,
          unsureCount: 1,
          unrecognizedCount: 1,
          notDetectedCount: 1,
          unresolvedCount: 2,
          detectorName: 'YuNet (mock)',
          recognizerName: 'SFace (mock)',
          matchThreshold: 0.36,
          unsureThreshold: 0.28,
          photos: const [
            RunPhotoSummary(
              photoId: 'mock-photo-01',
              width: 4032,
              height: 3024,
              detectedFaceCount: 4,
            ),
          ],
        );
        _seed.runs[index] = completed;
        return completed;
      }
    }
    return current;
  }

  @override
  Future<PaginatedResponse<VerificationFace>> listVerificationFaces({
    required String runId,
    int limit = 50,
    String? cursor,
  }) async {
    await Future<void>.delayed(const Duration(milliseconds: 200));
    return PaginatedResponse<VerificationFace>(
      items: List.unmodifiable(_seed.faces),
      nextCursor: null,
    );
  }

  @override
  Future<Uint8List?> getVerificationPhotoBytes({
    required String runId,
    required String photoId,
  }) async {
    // Local mock has no image bytes; live API will stream the private JPEG.
    return null;
  }

  @override
  Future<VerificationFace> reviewFace({
    required String runId,
    required String faceId,
    required ReviewStatus reviewStatus,
    String? playerId,
    String? reason,
  }) async {
    await Future<void>.delayed(const Duration(milliseconds: 200));
    final index = _seed.faces.indexWhere((f) => f.faceId == faceId);
    final current = index >= 0 ? _seed.faces[index] : _seed.faces.first;
    final updated = VerificationFace(
      faceId: current.faceId,
      photoId: current.photoId,
      box: current.box,
      qualityScore: current.qualityScore,
      recognitionStatus: current.recognitionStatus,
      reviewStatus: reviewStatus,
      suggestedPlayerId: current.suggestedPlayerId,
      suggestedPlayerName: current.suggestedPlayerName,
      suggestedPlayerCrsId: current.suggestedPlayerCrsId,
      similarityScore: current.similarityScore,
      confirmedPlayerId:
          reviewStatus == ReviewStatus.confirmed ? playerId ?? current.suggestedPlayerId : null,
      overridePlayerId:
          reviewStatus == ReviewStatus.overridden ? playerId : null,
      overrideReason: reason,
      crossTeamFlag: current.crossTeamFlag,
      reviewedBy: 'mock-referee-01',
      reviewedAt: DateTime.now().toUtc(),
    );
    if (index >= 0) {
      _seed.faces[index] = updated;
    }
    return updated;
  }

  @override
  Future<AttendanceRecord> updateAttendance({
    required String runId,
    required String playerId,
    required AttendanceStatus status,
    required AttendanceMethod method,
    String? reason,
  }) async {
    await Future<void>.delayed(const Duration(milliseconds: 200));
    final index = _seed.attendance.indexWhere((a) => a.playerId == playerId);
    final current =
        index >= 0 ? _seed.attendance[index] : _seed.attendance.first;
    final updated = AttendanceRecord(
      playerId: current.playerId,
      crsId: current.crsId,
      playerName: current.playerName,
      detectionStatus: current.detectionStatus,
      attendanceStatus: status,
      method: method,
      reason: reason,
      confirmedBy: 'mock-referee-01',
      confirmedAt: DateTime.now().toUtc(),
    );
    if (index >= 0) {
      _seed.attendance[index] = updated;
    }
    return updated;
  }

  @override
  Future<VerificationRun> finalizeRun({
    required String runId,
    String? idempotencyKey,
  }) async {
    await Future<void>.delayed(const Duration(milliseconds: 300));
    final index = _seed.runs.indexWhere((r) => r.id == runId);
    final current = index >= 0 ? _seed.runs[index] : _seed.runs.first;
    final finalized = VerificationRun(
      id: current.id,
      teamId: current.teamId,
      teamName: current.teamName,
      ageGroup: current.ageGroup,
      refereeId: current.refereeId,
      status: RunStatus.finalized,
      createdAt: current.createdAt,
      processingStartedAt: current.processingStartedAt,
      processingCompletedAt: current.processingCompletedAt,
      finalizedAt: DateTime.now().toUtc(),
      detectedFaceCount: current.detectedFaceCount,
      verifiedCandidateCount: current.verifiedCandidateCount,
      unsureCount: current.unsureCount,
      unrecognizedCount: current.unrecognizedCount,
      notDetectedCount: current.notDetectedCount,
      unresolvedCount: 0,
      detectorName: current.detectorName,
      recognizerName: current.recognizerName,
      matchThreshold: current.matchThreshold,
      unsureThreshold: current.unsureThreshold,
      photos: current.photos,
    );
    if (index >= 0) {
      _seed.runs[index] = finalized;
    }
    return finalized;
  }

  @override
  Future<PaginatedResponse<AttendanceRecord>> getRunAttendance({
    required String runId,
    int limit = 50,
    String? cursor,
  }) async {
    await Future<void>.delayed(const Duration(milliseconds: 200));
    return PaginatedResponse<AttendanceRecord>(
      items: List.unmodifiable(_seed.attendance),
      nextCursor: null,
    );
  }
}
