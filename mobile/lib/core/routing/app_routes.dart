import '../../domain/models/models.dart';

/// Named route constants covering every Version 1 screen.
abstract final class AppRoutes {
  static const String login = '/login';
  static const String home = '/home';
  static const String staffManagement = '/admin/staff';
  static const String tournamentsTeams = '/tournaments-teams';
  static const String teamRoster = '/team-roster';
  static const String registrationEntry = '/registration';
  static const String playerForm = '/registration/player-form';
  static const String registrationCamera = '/registration/camera';
  static const String groupCapture = '/verification/capture';
  static const String processing = '/verification/processing';
  static const String results = '/verification/results';
  static const String manualReview = '/verification/manual-review';
  static const String finalizationSummary = '/verification/finalize';
  static const String history = '/verifications/history';
  static const String runDetails = '/verifications/details';
  static const String cameraTrial = '/camera-trial';
}

class TeamRouteArgs {
  const TeamRouteArgs({required this.team});
  final Team team;
}

class PlayerFormRouteArgs {
  const PlayerFormRouteArgs({this.team});
  final Team? team;
}

class RegistrationCameraRouteArgs {
  const RegistrationCameraRouteArgs({
    required this.player,
    required this.team,
  });
  final Player player;
  final Team team;
}

class VerificationRunRouteArgs {
  const VerificationRunRouteArgs({required this.runId, this.initialRun});
  final String runId;
  final VerificationRun? initialRun;
}

class ManualReviewRouteArgs {
  const ManualReviewRouteArgs({
    required this.runId,
    this.face,
    this.attendanceRecord,
  });
  final String runId;
  final VerificationFace? face;
  final AttendanceRecord? attendanceRecord;
}
