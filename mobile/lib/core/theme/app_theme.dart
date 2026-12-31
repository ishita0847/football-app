import 'package:flutter/material.dart';

/// Semantic color tokens separating **AI suggestions** (outlined, soft tinted)
/// from **referee-confirmed attendance** (solid filled, high contrast).
@immutable
class AppStatusColors extends ThemeExtension<AppStatusColors> {
  const AppStatusColors({
    required this.aiSuggested,
    required this.aiSuggestedBg,
    required this.aiUnsure,
    required this.aiUnsureBg,
    required this.aiUnrecognized,
    required this.aiUnrecognizedBg,
    required this.notDetected,
    required this.notDetectedBg,
    required this.confirmedPresent,
    required this.confirmedPresentFg,
    required this.confirmedAbsent,
    required this.confirmedAbsentFg,
    required this.manualVerified,
    required this.manualVerifiedFg,
  });

  // AI Suggestions — visually lighter, always paired with outlined styling.
  final Color aiSuggested;
  final Color aiSuggestedBg;
  final Color aiUnsure;
  final Color aiUnsureBg;
  final Color aiUnrecognized;
  final Color aiUnrecognizedBg;
  final Color notDetected;
  final Color notDetectedBg;

  // Referee-confirmed decisions — solid filled, strong contrast.
  final Color confirmedPresent;
  final Color confirmedPresentFg;
  final Color confirmedAbsent;
  final Color confirmedAbsentFg;
  final Color manualVerified;
  final Color manualVerifiedFg;

  static const light = AppStatusColors(
    aiSuggested: Color(0xFF1565C0), // Blue outline (suggestion, not confirmed)
    aiSuggestedBg: Color(0xFFE3F2FD),
    aiUnsure: Color(0xFFB45309), // Amber outline
    aiUnsureBg: Color(0xFFFEF3C7),
    aiUnrecognized: Color(0xFF6B7280), // Neutral slate outline
    aiUnrecognizedBg: Color(0xFFF3F4F6),
    notDetected: Color(0xFF5B21B6), // Violet outline (never means absent)
    notDetectedBg: Color(0xFFEDE9FE),
    confirmedPresent: Color(0xFF166534), // Solid pitch green
    confirmedPresentFg: Colors.white,
    confirmedAbsent: Color(0xFF991B1B), // Solid deep red
    confirmedAbsentFg: Colors.white,
    manualVerified: Color(0xFF0F766E), // Solid teal
    manualVerifiedFg: Colors.white,
  );

  static const dark = AppStatusColors(
    aiSuggested: Color(0xFF90CAF9),
    aiSuggestedBg: Color(0xFF0D2B4E),
    aiUnsure: Color(0xFFFCD34D),
    aiUnsureBg: Color(0xFF3E2A06),
    aiUnrecognized: Color(0xFFD1D5DB),
    aiUnrecognizedBg: Color(0xFF27272A),
    notDetected: Color(0xFFC4B5FD),
    notDetectedBg: Color(0xFF2E1A5B),
    confirmedPresent: Color(0xFF22C55E),
    confirmedPresentFg: Color(0xFF052E16),
    confirmedAbsent: Color(0xFFEF4444),
    confirmedAbsentFg: Color(0xFF450A0A),
    manualVerified: Color(0xFF2DD4BF),
    manualVerifiedFg: Color(0xFF042F2E),
  );

  @override
  AppStatusColors copyWith({
    Color? aiSuggested,
    Color? aiSuggestedBg,
    Color? aiUnsure,
    Color? aiUnsureBg,
    Color? aiUnrecognized,
    Color? aiUnrecognizedBg,
    Color? notDetected,
    Color? notDetectedBg,
    Color? confirmedPresent,
    Color? confirmedPresentFg,
    Color? confirmedAbsent,
    Color? confirmedAbsentFg,
    Color? manualVerified,
    Color? manualVerifiedFg,
  }) {
    return AppStatusColors(
      aiSuggested: aiSuggested ?? this.aiSuggested,
      aiSuggestedBg: aiSuggestedBg ?? this.aiSuggestedBg,
      aiUnsure: aiUnsure ?? this.aiUnsure,
      aiUnsureBg: aiUnsureBg ?? this.aiUnsureBg,
      aiUnrecognized: aiUnrecognized ?? this.aiUnrecognized,
      aiUnrecognizedBg: aiUnrecognizedBg ?? this.aiUnrecognizedBg,
      notDetected: notDetected ?? this.notDetected,
      notDetectedBg: notDetectedBg ?? this.notDetectedBg,
      confirmedPresent: confirmedPresent ?? this.confirmedPresent,
      confirmedPresentFg: confirmedPresentFg ?? this.confirmedPresentFg,
      confirmedAbsent: confirmedAbsent ?? this.confirmedAbsent,
      confirmedAbsentFg: confirmedAbsentFg ?? this.confirmedAbsentFg,
      manualVerified: manualVerified ?? this.manualVerified,
      manualVerifiedFg: manualVerifiedFg ?? this.manualVerifiedFg,
    );
  }

  @override
  AppStatusColors lerp(ThemeExtension<AppStatusColors>? other, double t) {
    if (other is! AppStatusColors) return this;
    return AppStatusColors(
      aiSuggested: Color.lerp(aiSuggested, other.aiSuggested, t)!,
      aiSuggestedBg: Color.lerp(aiSuggestedBg, other.aiSuggestedBg, t)!,
      aiUnsure: Color.lerp(aiUnsure, other.aiUnsure, t)!,
      aiUnsureBg: Color.lerp(aiUnsureBg, other.aiUnsureBg, t)!,
      aiUnrecognized: Color.lerp(aiUnrecognized, other.aiUnrecognized, t)!,
      aiUnrecognizedBg: Color.lerp(aiUnrecognizedBg, other.aiUnrecognizedBg, t)!,
      notDetected: Color.lerp(notDetected, other.notDetected, t)!,
      notDetectedBg: Color.lerp(notDetectedBg, other.notDetectedBg, t)!,
      confirmedPresent: Color.lerp(confirmedPresent, other.confirmedPresent, t)!,
      confirmedPresentFg:
          Color.lerp(confirmedPresentFg, other.confirmedPresentFg, t)!,
      confirmedAbsent: Color.lerp(confirmedAbsent, other.confirmedAbsent, t)!,
      confirmedAbsentFg:
          Color.lerp(confirmedAbsentFg, other.confirmedAbsentFg, t)!,
      manualVerified: Color.lerp(manualVerified, other.manualVerified, t)!,
      manualVerifiedFg: Color.lerp(manualVerifiedFg, other.manualVerifiedFg, t)!,
    );
  }
}

/// Shared Material 3 theme for the Player Face Verification App.
abstract final class AppTheme {
  static const Color _seedColor = Color(0xFF1B5E20); // Pitch green

  static ThemeData light() {
    final colorScheme = ColorScheme.fromSeed(
      seedColor: _seedColor,
      brightness: Brightness.light,
    );
    return _baseTheme(colorScheme, AppStatusColors.light);
  }

  static ThemeData dark() {
    final colorScheme = ColorScheme.fromSeed(
      seedColor: _seedColor,
      brightness: Brightness.dark,
    );
    return _baseTheme(colorScheme, AppStatusColors.dark);
  }

  static ThemeData _baseTheme(
    ColorScheme colorScheme,
    AppStatusColors statusColors,
  ) {
    return ThemeData(
      useMaterial3: true,
      colorScheme: colorScheme,
      extensions: [statusColors],
      appBarTheme: AppBarTheme(
        centerTitle: true,
        backgroundColor: colorScheme.surface,
        foregroundColor: colorScheme.onSurface,
        elevation: 0,
      ),
      cardTheme: CardThemeData(
        elevation: 0,
        shape: RoundedRectangleBorder(
          borderRadius: BorderRadius.circular(16),
          side: BorderSide(color: colorScheme.outlineVariant),
        ),
      ),
      inputDecorationTheme: InputDecorationTheme(
        border: OutlineInputBorder(
          borderRadius: BorderRadius.circular(12),
        ),
        filled: true,
      ),
    );
  }
}

extension AppStatusColorsContext on BuildContext {
  AppStatusColors get statusColors =>
      Theme.of(this).extension<AppStatusColors>() ?? AppStatusColors.light;
}
