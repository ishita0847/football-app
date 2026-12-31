import 'package:flutter/material.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:football_app/core/theme/app_theme.dart';
import 'package:football_app/core/widgets/status_badge.dart';
import 'package:football_app/core/widgets/team_progress_bar.dart';
import 'package:football_app/domain/models/models.dart';

void main() {
  testWidgets('TeamSummaryCard displays age_group and photos_completed/player_count', (
    tester,
  ) async {
    const team = Team(
      id: 'tm-1',
      tournamentId: 't-1',
      name: 'Lions',
      ageGroup: AgeGroup.u15,
      playerCount: 18,
      photosCompleted: 16,
      logoUrl: null,
    );

    await tester.pumpWidget(
      MaterialApp(
        theme: AppTheme.light(),
        home: const Scaffold(body: TeamSummaryCard(team: team)),
      ),
    );

    expect(find.text('Lions'), findsOneWidget);
    expect(find.text('U15'), findsOneWidget);
    expect(find.text('Under 15'), findsOneWidget);
    expect(find.text('16/18'), findsOneWidget);
  });

  testWidgets('AI suggestion and confirmed attendance badges stay distinct', (
    tester,
  ) async {
    await tester.pumpWidget(
      MaterialApp(
        theme: AppTheme.light(),
        home: const Scaffold(
          body: Column(
            children: [
              AiSuggestionBadge(status: RecognitionStatus.verifiedCandidate),
              AttendanceBadge(
                status: AttendanceStatus.present,
                method: AttendanceMethod.faceConfirmed,
              ),
              DetectionBadge(status: DetectionStatus.notDetected),
            ],
          ),
        ),
      ),
    );

    expect(find.text('AI Suggested (Unconfirmed)'), findsOneWidget);
    expect(find.text('Present · Face Confirmed'), findsOneWidget);
    expect(find.text('Not Detected (Check)'), findsOneWidget);
  });
}
