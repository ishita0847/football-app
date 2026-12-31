import 'package:flutter/material.dart';

import '../../features/auth/screens/login_screen.dart';
import '../../features/camera_trial/screens/camera_trial_screen.dart';
import '../../features/home/screens/role_home_screen.dart';
import '../../features/registration/screens/player_form_screen.dart';
import '../../features/registration/screens/registration_camera_screen.dart';
import '../../features/registration/screens/registration_entry_screen.dart';
import '../../features/staff/screens/staff_management_screen.dart';
import '../../features/teams/screens/team_roster_screen.dart';
import '../../features/teams/screens/tournaments_teams_screen.dart';
import '../../features/verification/screens/finalization_summary_screen.dart';
import '../../features/verification/screens/history_screen.dart';
import '../../features/verification/screens/manual_review_screen.dart';
import '../../features/verification/screens/processing_state_screen.dart';
import '../../features/verification/screens/results_screen.dart';
import '../../features/verification/screens/run_details_screen.dart';
import '../../features/verification/screens/team_picker_camera_screen.dart';
import 'app_routes.dart';

/// Central route table.
///
/// **Shravani handoff:** Plug your real results, manual review, finalization,
/// history, and run-details screens directly into the cases under
/// `// Verification & Results (Shravani)`.
abstract final class AppRouter {
  static Route<dynamic> onGenerateRoute(RouteSettings settings) {
    return MaterialPageRoute<dynamic>(
      settings: settings,
      builder: (_) => switch (settings.name) {
        AppRoutes.login => const LoginScreen(),
        AppRoutes.home => const RoleHomeScreen(),
        AppRoutes.staffManagement => const StaffManagementScreen(),
        AppRoutes.tournamentsTeams => const TournamentsTeamsScreen(),
        AppRoutes.teamRoster => TeamRosterScreen(
            team: (settings.arguments! as TeamRouteArgs).team,
          ),
        AppRoutes.registrationEntry => const RegistrationEntryScreen(),
        AppRoutes.playerForm => PlayerFormScreen(
            team: (settings.arguments as PlayerFormRouteArgs?)?.team,
          ),
        AppRoutes.registrationCamera => RegistrationCameraScreen(
            player: (settings.arguments! as RegistrationCameraRouteArgs).player,
            team: (settings.arguments! as RegistrationCameraRouteArgs).team,
          ),
        AppRoutes.groupCapture => const TeamPickerCameraScreen(),
        AppRoutes.processing => ProcessingStateScreen(
            runId: (settings.arguments! as VerificationRunRouteArgs).runId,
            initialRun:
                (settings.arguments! as VerificationRunRouteArgs).initialRun,
          ),

        // Verification & Results (Shravani) — replace widgets below as needed:
        AppRoutes.results => ResultsScreen(
            runId: (settings.arguments! as VerificationRunRouteArgs).runId,
            initialRun:
                (settings.arguments! as VerificationRunRouteArgs).initialRun,
          ),
        AppRoutes.manualReview => ManualReviewScreen(
            runId: (settings.arguments! as ManualReviewRouteArgs).runId,
            face: (settings.arguments! as ManualReviewRouteArgs).face,
            attendanceRecord: (settings.arguments! as ManualReviewRouteArgs)
                .attendanceRecord,
          ),
        AppRoutes.finalizationSummary => FinalizationSummaryScreen(
            runId: (settings.arguments! as VerificationRunRouteArgs).runId,
            initialRun:
                (settings.arguments! as VerificationRunRouteArgs).initialRun,
          ),
        AppRoutes.history => const HistoryScreen(),
        AppRoutes.runDetails => RunDetailsScreen(
            runId: (settings.arguments! as VerificationRunRouteArgs).runId,
            initialRun:
                (settings.arguments! as VerificationRunRouteArgs).initialRun,
          ),

        AppRoutes.cameraTrial => const CameraTrialScreen(),
        _ => const LoginScreen(),
      },
    );
  }
}
