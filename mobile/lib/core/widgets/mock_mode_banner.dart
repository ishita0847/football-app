import 'package:flutter/material.dart';

import '../di/app_dependencies.dart';

/// Displays a subtle banner indicating whether data comes from local mocks
/// or Zoya's remote HTTPS server.
class MockModeBanner extends StatelessWidget {
  const MockModeBanner({
    super.key,
    this.featureUsesLocalMock = false,
  });

  /// Set `true` on screens whose backing service is still a local mock adapter
  /// even when `API_BASE_URL` is active for Auth/Admin/Teams.
  final bool featureUsesLocalMock;

  @override
  Widget build(BuildContext context) {
    final deps = AppScope.of(context);
    final isMock = deps.useLocalMocks || featureUsesLocalMock;
    if (!isMock) {
      return const SizedBox.shrink();
    }

    final scheme = Theme.of(context).colorScheme;
    final label = deps.useLocalMocks
        ? 'LOCAL MOCK MODE — Synthetic data only'
        : 'LOCAL MOCK ADAPTER — Live endpoint pending';

    return Container(
      width: double.infinity,
      padding: const EdgeInsets.symmetric(horizontal: 12, vertical: 6),
      color: scheme.tertiaryContainer,
      child: Row(
        mainAxisAlignment: MainAxisAlignment.center,
        children: [
          Icon(
            Icons.science_outlined,
            size: 14,
            color: scheme.onTertiaryContainer,
          ),
          const SizedBox(width: 6),
          Flexible(
            child: Text(
              label,
              overflow: TextOverflow.ellipsis,
              style: Theme.of(context).textTheme.labelSmall?.copyWith(
                    color: scheme.onTertiaryContainer,
                    fontWeight: FontWeight.w600,
                  ),
            ),
          ),
        ],
      ),
    );
  }
}
