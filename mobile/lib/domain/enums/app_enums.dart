/// Machine-readable enums matching v0.1 of the Player Face Verification API contract.
library;

enum UserRole {
  admin('admin', 'Admin'),
  registrar('registrar', 'Registrar'),
  referee('referee', 'Referee');

  const UserRole(this.apiValue, this.label);

  final String apiValue;
  final String label;

  static UserRole fromJson(String? value) {
    return UserRole.values.firstWhere(
      (role) => role.apiValue == value,
      orElse: () => throw FormatException('Unknown UserRole: $value'),
    );
  }
}

/// Team age group (strictly two categories: `U15` and `U17`).
enum AgeGroup {
  u15('U15', 'Under 15'),
  u17('U17', 'Under 17');

  const AgeGroup(this.apiValue, this.label);

  final String apiValue;
  final String label;

  static AgeGroup fromJson(String? value) {
    return AgeGroup.values.firstWhere(
      (group) => group.apiValue == value,
      orElse: () => throw FormatException('Unknown AgeGroup: $value'),
    );
  }
}

/// Verification run lifecycle status.
enum RunStatus {
  processing('processing', 'Processing'),
  reviewRequired('review_required', 'Review Required'),
  finalized('finalized', 'Finalized'),
  failed('failed', 'Failed');

  const RunStatus(this.apiValue, this.label);

  final String apiValue;
  final String label;

  bool get isTerminal => this == finalized || this == failed;

  static RunStatus fromJson(String? value) {
    return RunStatus.values.firstWhere(
      (status) => status.apiValue == value,
      orElse: () => throw FormatException('Unknown RunStatus: $value'),
    );
  }
}

/// AI face recognition suggestion status (NOT confirmed attendance).
enum RecognitionStatus {
  verifiedCandidate('verified_candidate', 'AI Suggested'),
  unsure('unsure', 'Unsure'),
  unrecognized('unrecognized', 'Unrecognized');

  const RecognitionStatus(this.apiValue, this.label);

  final String apiValue;
  final String label;

  static RecognitionStatus fromJson(String? value) {
    return RecognitionStatus.values.firstWhere(
      (status) => status.apiValue == value,
      orElse: () => throw FormatException('Unknown RecognitionStatus: $value'),
    );
  }
}

/// Whether a roster player was detected in submitted group photos.
///
/// IMPORTANT: `not_detected` NEVER means absent.
enum DetectionStatus {
  detected('detected', 'Detected'),
  notDetected('not_detected', 'Not Detected');

  const DetectionStatus(this.apiValue, this.label);

  final String apiValue;
  final String label;

  static DetectionStatus fromJson(String? value) {
    return DetectionStatus.values.firstWhere(
      (status) => status.apiValue == value,
      orElse: () => throw FormatException('Unknown DetectionStatus: $value'),
    );
  }
}

/// Referee review decision on a detected face.
enum ReviewStatus {
  pending('pending', 'Pending Review'),
  confirmed('confirmed', 'Confirmed'),
  overridden('overridden', 'Overridden'),
  notPlayer('not_player', 'Not a Player');

  const ReviewStatus(this.apiValue, this.label);

  final String apiValue;
  final String label;

  bool get isResolved => this != pending;

  static ReviewStatus fromJson(String? value) {
    return ReviewStatus.values.firstWhere(
      (status) => status.apiValue == value,
      orElse: () => throw FormatException('Unknown ReviewStatus: $value'),
    );
  }
}

/// Referee-confirmed attendance decision for a roster player.
enum AttendanceStatus {
  undecided('undecided', 'Undecided'),
  present('present', 'Present'),
  absent('absent', 'Absent');

  const AttendanceStatus(this.apiValue, this.label);

  final String apiValue;
  final String label;

  bool get isDecided => this != undecided;

  static AttendanceStatus fromJson(String? value) {
    return AttendanceStatus.values.firstWhere(
      (status) => status.apiValue == value,
      orElse: () => throw FormatException('Unknown AttendanceStatus: $value'),
    );
  }
}

/// Method recorded when a referee decides a player's attendance.
enum AttendanceMethod {
  faceConfirmed('face_confirmed', 'Face Confirmed'),
  manual('manual', 'Manual Check');

  const AttendanceMethod(this.apiValue, this.label);

  final String apiValue;
  final String label;

  static AttendanceMethod fromJson(String? value) {
    return AttendanceMethod.values.firstWhere(
      (method) => method.apiValue == value,
      orElse: () => throw FormatException('Unknown AttendanceMethod: $value'),
    );
  }
}
