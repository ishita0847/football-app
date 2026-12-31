import 'package:flutter_test/flutter_test.dart';
import 'package:football_app/core/network/paginated_response.dart';
import 'package:football_app/domain/models/models.dart';

void main() {
  test('parses exact Zoya v0.1 LoginResponse & GET /auth/me user (minimal fields)', () {
    final login = LoginResponse.fromJson({
      'access_token': 'mock-token',
      'expires_at': '2027-01-05T18:00:00Z',
      'user': {'id': 'u-1', 'name': 'Test Referee', 'role': 'referee'},
    });

    expect(login.accessToken, 'mock-token');
    expect(login.user.id, 'u-1');
    expect(login.user.role, UserRole.referee);
    expect(login.user.email, isNull);
    expect(login.user.createdAt, isNull);

    final me = User.fromJson({
      'id': 'u-1',
      'name': 'Test Referee',
      'role': 'referee',
    });
    expect(me.name, 'Test Referee');
  });

  test('parses exact Zoya v0.1 Team fields and photos_completed / player_count ratio', () {
    final team = Team.fromJson({
      'id': 'tm-1',
      'tournament_id': 't-1',
      'name': 'Lions',
      'age_group': 'U15',
      'player_count': 20,
      'photos_completed': 16,
      'logo_url': null,
    });

    expect(team.ageGroup, AgeGroup.u15);
    expect(team.playerCount, 20);
    expect(team.photosCompleted, 16);
    expect(team.photoProgressLabel, '16/20');
    expect(team.photoCompletionRatio, closeTo(0.8, 0.001));
    expect(team.logoUrl, isNull);

    // Zero players must not divide by zero.
    const emptyTeam = Team(
      id: 'tm-empty',
      tournamentId: 't-1',
      name: 'Empty FC',
      ageGroup: AgeGroup.u17,
      playerCount: 0,
      photosCompleted: 0,
    );
    expect(emptyTeam.photoProgressLabel, '0/0');
    expect(emptyTeam.photoCompletionRatio, 0.0);
  });

  test('parses exact Zoya v0.1 TeamStaffAssignment payload', () {
    final assignment = TeamStaffAssignment.fromJson({
      'user_ids': ['u-1', 'u-2'],
    });
    expect(assignment.userIds, ['u-1', 'u-2']);
    expect(assignment.toJson(), {
      'user_ids': ['u-1', 'u-2'],
    });
  });

  test('parses Player roster item with crs_id and ignores unknown fields', () {
    final player = Player.fromJson({
      'id': 'p-1',
      'team_id': 'tm-1',
      'full_name': 'Test Player',
      'crs_id': 'PL0000000001',
      'jersey_number': 7,
      'status': 'active',
      'consent_status': 'given', // Legacy/unknown field must be safely ignored.
      'face_sample_count': 0,
    });

    expect(player.crsId, 'PL0000000001');
    expect(player.hasRegistrationPhoto, isFalse);
    expect(player.toJson().containsKey('consent_status'), isFalse);
  });

  test('parses all v0.1 status enums and strictly two AgeGroup values', () {
    expect(AgeGroup.values.map((g) => g.apiValue).toList(), ['U15', 'U17']);

    expect(RunStatus.fromJson('processing'), RunStatus.processing);
    expect(RunStatus.fromJson('review_required'), RunStatus.reviewRequired);
    expect(RunStatus.fromJson('finalized'), RunStatus.finalized);
    expect(RunStatus.fromJson('failed'), RunStatus.failed);

    expect(
      RecognitionStatus.fromJson('verified_candidate'),
      RecognitionStatus.verifiedCandidate,
    );
    expect(RecognitionStatus.fromJson('unsure'), RecognitionStatus.unsure);
    expect(
      RecognitionStatus.fromJson('unrecognized'),
      RecognitionStatus.unrecognized,
    );

    expect(DetectionStatus.fromJson('detected'), DetectionStatus.detected);
    expect(DetectionStatus.fromJson('not_detected'), DetectionStatus.notDetected);

    expect(ReviewStatus.fromJson('pending'), ReviewStatus.pending);
    expect(ReviewStatus.fromJson('confirmed'), ReviewStatus.confirmed);
    expect(ReviewStatus.fromJson('overridden'), ReviewStatus.overridden);
    expect(ReviewStatus.fromJson('not_player'), ReviewStatus.notPlayer);

    expect(AttendanceStatus.fromJson('undecided'), AttendanceStatus.undecided);
    expect(AttendanceStatus.fromJson('present'), AttendanceStatus.present);
    expect(AttendanceStatus.fromJson('absent'), AttendanceStatus.absent);

    expect(
      AttendanceMethod.fromJson('face_confirmed'),
      AttendanceMethod.faceConfirmed,
    );
    expect(AttendanceMethod.fromJson('manual'), AttendanceMethod.manual);
  });

  test('parses FaceBox and PaginatedResponse', () {
    final page = PaginatedResponse.fromJson(
      {
        'items': [
          {
            'face_id': 'face-1',
            'photo_id': 'photo-1',
            'box': {'x': 120, 'y': 240, 'width': 180, 'height': 220},
            'quality_score': 0.88,
            'recognition_status': 'verified_candidate',
            'review_status': 'pending',
          },
        ],
        'next_cursor': null,
      },
      VerificationFace.fromJson,
    );

    expect(page.items, hasLength(1));
    expect(page.hasMore, isFalse);
    expect(page.items.first.box.x, 120);
    expect(page.items.first.box.width, 180);
  });
}
