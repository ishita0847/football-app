import '../../domain/models/models.dart';

/// Shared synthetic in-memory seed data for local mock mode only.
///
/// Reflects updated contract fields:
/// - Teams: `age_group` (`U15` / `U17`), `player_count`, `photos_completed`, `logo_url`
/// - Players: required unique `crs_id` (e.g., `PL0000506233`)
class MockSeedData {
  MockSeedData() {
    final now = DateTime.now().toUtc();
    final earlier = now.subtract(const Duration(hours: 2));

    users = [
      User(
        id: 'u-1',
        name: 'Test Referee',
        email: 'ref@example.com',
        role: UserRole.referee,
        status: 'active',
        createdAt: now.subtract(const Duration(days: 12)),
      ),
      User(
        id: 'u-2',
        name: 'Test Registrar',
        email: 'reg@example.com',
        role: UserRole.registrar,
        status: 'active',
        createdAt: now.subtract(const Duration(days: 11)),
      ),
    ];

    tournaments = [
      Tournament(
        id: '11111111-1111-4111-8111-111111111111',
        name: 'Inter-School Cup 2026',
        startDate: '2026-12-20',
        endDate: '2027-01-05',
        status: 'active',
        createdAt: now.subtract(const Duration(days: 10)),
      ),
    ];

    teams = [
      Team(
        id: '22222222-2222-4222-8222-222222222201',
        tournamentId: tournaments.first.id,
        name: 'Deccan Falcons',
        ageGroup: AgeGroup.u17,
        playerCount: 20,
        photosCompleted: 16,
        logoUrl: null,
        createdAt: now.subtract(const Duration(days: 8)),
      ),
      Team(
        id: '22222222-2222-4222-8222-222222222202',
        tournamentId: tournaments.first.id,
        name: 'Sahyadri Strikers',
        ageGroup: AgeGroup.u15,
        playerCount: 18,
        photosCompleted: 18,
        logoUrl: null,
        createdAt: now.subtract(const Duration(days: 7)),
      ),
    ];

    players = [
      Player(
        id: '33333333-3333-4333-8333-333333333301',
        teamId: teams[0].id,
        crsId: 'PL0000506233',
        fullName: 'Aarav Kulkarni',
        jerseyNumber: 9,
        status: 'active',
        faceSampleCount: 2,
        createdAt: now.subtract(const Duration(days: 5)),
        updatedAt: now.subtract(const Duration(days: 2)),
      ),
      Player(
        id: '33333333-3333-4333-8333-333333333302',
        teamId: teams[0].id,
        crsId: 'PL0000506234',
        fullName: 'Rohan Deshmukh',
        jerseyNumber: 4,
        status: 'active',
        faceSampleCount: 1,
        createdAt: now.subtract(const Duration(days: 5)),
        updatedAt: now.subtract(const Duration(days: 2)),
      ),
      Player(
        id: '33333333-3333-4333-8333-333333333303',
        teamId: teams[0].id,
        crsId: 'PL0000506235',
        fullName: 'Kabir Joshi',
        jerseyNumber: 1,
        status: 'active',
        faceSampleCount: 1,
        createdAt: now.subtract(const Duration(days: 4)),
        updatedAt: now.subtract(const Duration(days: 2)),
      ),
      Player(
        id: '33333333-3333-4333-8333-333333333304',
        teamId: teams[0].id,
        crsId: 'PL0000506236',
        fullName: 'Vivaan Patil',
        jerseyNumber: 11,
        status: 'active',
        faceSampleCount: 0,
        createdAt: now.subtract(const Duration(days: 3)),
        updatedAt: now.subtract(const Duration(days: 3)),
      ),
    ];

    duplicateAlerts = [
      DuplicateAlert(
        id: '44444444-4444-4444-8444-444444444401',
        tournamentId: tournaments.first.id,
        playerId: players[0].id,
        playerCrsId: players[0].crsId,
        matchedPlayerId: '33333333-3333-4333-8333-333333333399',
        matchedPlayerCrsId: 'PL0000506999',
        similarityScore: 0.52,
        status: 'pending',
        createdAt: earlier,
      ),
    ];

    runs = [
      VerificationRun(
        id: '55555555-5555-4555-8555-555555555501',
        teamId: teams[0].id,
        teamName: teams[0].name,
        ageGroup: teams[0].ageGroup,
        refereeId: '00000000-0000-4000-8000-000000000003',
        status: RunStatus.reviewRequired,
        createdAt: earlier,
        processingStartedAt: earlier.add(const Duration(seconds: 1)),
        processingCompletedAt: earlier.add(const Duration(seconds: 9)),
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
      ),
      VerificationRun(
        id: '55555555-5555-4555-8555-555555555502',
        teamId: teams[1].id,
        teamName: teams[1].name,
        ageGroup: teams[1].ageGroup,
        refereeId: '00000000-0000-4000-8000-000000000003',
        status: RunStatus.finalized,
        createdAt: now.subtract(const Duration(days: 1)),
        processingStartedAt: now.subtract(const Duration(days: 1)),
        processingCompletedAt: now.subtract(const Duration(hours: 23, minutes: 59)),
        finalizedAt: now.subtract(const Duration(hours: 23, minutes: 50)),
        detectedFaceCount: 18,
        verifiedCandidateCount: 16,
        unsureCount: 1,
        unrecognizedCount: 1,
        notDetectedCount: 0,
        unresolvedCount: 0,
        detectorName: 'YuNet (mock)',
        recognizerName: 'SFace (mock)',
        matchThreshold: 0.36,
        unsureThreshold: 0.28,
      ),
    ];

    faces = [
      const VerificationFace(
        faceId: 'face-01',
        photoId: 'mock-photo-01',
        box: FaceBox(x: 420, y: 680, width: 290, height: 340),
        qualityScore: 0.89,
        recognitionStatus: RecognitionStatus.verifiedCandidate,
        reviewStatus: ReviewStatus.pending,
        suggestedPlayerId: '33333333-3333-4333-8333-333333333301',
        suggestedPlayerName: 'Aarav Kulkarni',
        suggestedPlayerCrsId: 'PL0000506233',
        similarityScore: 0.64,
      ),
      const VerificationFace(
        faceId: 'face-02',
        photoId: 'mock-photo-01',
        box: FaceBox(x: 1120, y: 690, width: 280, height: 330),
        qualityScore: 0.84,
        recognitionStatus: RecognitionStatus.verifiedCandidate,
        reviewStatus: ReviewStatus.confirmed,
        suggestedPlayerId: '33333333-3333-4333-8333-333333333302',
        suggestedPlayerName: 'Rohan Deshmukh',
        suggestedPlayerCrsId: 'PL0000506234',
        confirmedPlayerId: '33333333-3333-4333-8333-333333333302',
        similarityScore: 0.58,
      ),
      const VerificationFace(
        faceId: 'face-03',
        photoId: 'mock-photo-01',
        box: FaceBox(x: 1840, y: 740, width: 210, height: 250),
        qualityScore: 0.51,
        recognitionStatus: RecognitionStatus.unsure,
        reviewStatus: ReviewStatus.pending,
        suggestedPlayerId: '33333333-3333-4333-8333-333333333303',
        suggestedPlayerName: 'Kabir Joshi',
        suggestedPlayerCrsId: 'PL0000506235',
        similarityScore: 0.31,
      ),
      const VerificationFace(
        faceId: 'face-04',
        photoId: 'mock-photo-01',
        box: FaceBox(x: 2490, y: 710, width: 260, height: 310),
        qualityScore: 0.77,
        recognitionStatus: RecognitionStatus.unrecognized,
        reviewStatus: ReviewStatus.pending,
        similarityScore: 0.19,
      ),
    ];

    attendance = [
      AttendanceRecord(
        playerId: players[0].id,
        crsId: players[0].crsId,
        playerName: players[0].fullName,
        detectionStatus: DetectionStatus.detected,
        attendanceStatus: AttendanceStatus.undecided,
      ),
      AttendanceRecord(
        playerId: players[1].id,
        crsId: players[1].crsId,
        playerName: players[1].fullName,
        detectionStatus: DetectionStatus.detected,
        attendanceStatus: AttendanceStatus.present,
        method: AttendanceMethod.faceConfirmed,
        confirmedBy: '00000000-0000-4000-8000-000000000003',
        confirmedAt: earlier.add(const Duration(minutes: 2)),
      ),
      AttendanceRecord(
        playerId: players[2].id,
        crsId: players[2].crsId,
        playerName: players[2].fullName,
        detectionStatus: DetectionStatus.detected,
        attendanceStatus: AttendanceStatus.undecided,
      ),
      AttendanceRecord(
        playerId: players[3].id,
        crsId: players[3].crsId,
        playerName: players[3].fullName,
        // `not_detected` NEVER means absent!
        detectionStatus: DetectionStatus.notDetected,
        attendanceStatus: AttendanceStatus.undecided,
      ),
    ];
  }

  late final List<User> users;
  late final List<Tournament> tournaments;
  late final List<Team> teams;
  late final List<Player> players;
  late final List<DuplicateAlert> duplicateAlerts;
  late final List<VerificationRun> runs;
  late final List<VerificationFace> faces;
  late final List<AttendanceRecord> attendance;
}
