import 'package:flutter/material.dart';

import '../../../core/routing/app_routes.dart';
import '../../../core/widgets/mock_mode_banner.dart';
import '../../../domain/models/models.dart';

/// Skeleton screen for Stage 3 in-app registration camera (face guide + quality
/// feedback + retake, NO gallery uploads).
class RegistrationCameraScreen extends StatelessWidget {
  const RegistrationCameraScreen({
    super.key,
    required this.player,
    required this.team,
  });

  final Player player;
  final Team team;

  @override
  Widget build(BuildContext context) {
    final theme = Theme.of(context);
    return Scaffold(
      appBar: AppBar(title: const Text('Registration Camera')),
      body: Column(
        children: [
          const MockModeBanner(featureUsesLocalMock: true),
          Expanded(
            child: Padding(
              padding: const EdgeInsets.all(20),
              child: Column(
                crossAxisAlignment: CrossAxisAlignment.stretch,
                children: [
                  Text(
                    '${player.fullName} · ${player.crsId}',
                    style: theme.textTheme.titleMedium?.copyWith(
                      fontWeight: FontWeight.w600,
                    ),
                  ),
                  Text(
                    '${team.name} (${team.ageGroup.label}) · In-app JPEG only',
                    style: theme.textTheme.bodySmall?.copyWith(
                      color: theme.colorScheme.onSurfaceVariant,
                    ),
                  ),
                  const SizedBox(height: 16),
                  Expanded(
                    child: Container(
                      decoration: BoxDecoration(
                        color: Colors.black87,
                        borderRadius: BorderRadius.circular(16),
                      ),
                      child: const Center(
                        child: Column(
                          mainAxisSize: MainAxisSize.min,
                          children: [
                            Icon(
                              Icons.face_retouching_natural,
                              size: 64,
                              color: Colors.white70,
                            ),
                            SizedBox(height: 12),
                            Text(
                              'Face-guide camera slot (Stage 3)\nReuses Stage 1 PhotoNormalizer',
                              textAlign: TextAlign.center,
                              style: TextStyle(color: Colors.white70),
                            ),
                          ],
                        ),
                      ),
                    ),
                  ),
                  const SizedBox(height: 16),
                  OutlinedButton.icon(
                    onPressed: () =>
                        Navigator.of(context).pushNamed(AppRoutes.cameraTrial),
                    icon: const Icon(Icons.camera_alt_outlined),
                    label: const Text('Test Stage 1 Camera Trial'),
                  ),
                ],
              ),
            ),
          ),
        ],
      ),
    );
  }
}
