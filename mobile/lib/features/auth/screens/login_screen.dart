import 'package:flutter/material.dart';

import '../../../core/di/app_dependencies.dart';
import '../../../core/network/api_error.dart';
import '../../../core/routing/app_routes.dart';
import '../../../core/widgets/mock_mode_banner.dart';

class LoginScreen extends StatefulWidget {
  const LoginScreen({super.key});

  @override
  State<LoginScreen> createState() => _LoginScreenState();
}

class _LoginScreenState extends State<LoginScreen> {
  final _formKey = GlobalKey<FormState>();
  final _emailController = TextEditingController();
  final _passwordController = TextEditingController();

  bool _isSubmitting = false;
  bool _isRestoringSession = false;
  bool _checkedStoredSession = false;
  bool _obscurePassword = true;
  String? _errorMessage;
  bool _showServerSettings = false;
  late TextEditingController _serverUrlController;

  @override
  void initState() {
    super.initState();
    _serverUrlController = TextEditingController();
  }

  @override
  void didChangeDependencies() {
    super.didChangeDependencies();
    final deps = AppScope.of(context);
    if (_serverUrlController.text.isEmpty && deps.config.apiBaseUrl.isNotEmpty) {
      _serverUrlController.text = deps.config.apiBaseUrl;
    }
    final notice = deps.session.sessionNotice;
    if (notice != null) {
      _errorMessage = notice;
      deps.session.consumeSessionNotice();
    }
    if (!_checkedStoredSession) {
      _checkedStoredSession = true;
      _tryRestoreSession();
    }
  }

  Future<void> _tryRestoreSession() async {
    final deps = AppScope.of(context);
    if (deps.useLocalMocks) return;

    final stored = await deps.tokenStorage.readSession();
    if (stored == null || stored.isExpired()) return;

    if (mounted) {
      setState(() => _isRestoringSession = true);
    }
    try {
      final user = await deps.authService.getCurrentUser();
      deps.session.setAuthenticated(user);
      if (mounted) {
        Navigator.of(context).pushReplacementNamed(AppRoutes.home);
      }
    } on ApiError catch (e) {
      if (mounted && !e.isUnauthorized) {
        setState(() => _errorMessage = e.message);
      }
    } catch (_) {
      // Fall back to the login form cleanly without blocking the user.
    } finally {
      if (mounted) {
        setState(() => _isRestoringSession = false);
      }
    }
  }

  @override
  void dispose() {
    _emailController.dispose();
    _passwordController.dispose();
    _serverUrlController.dispose();
    super.dispose();
  }

  Future<void> _submit() async {
    if (!_formKey.currentState!.validate() || _isSubmitting) return;
    final deps = AppScope.of(context);

    if (!deps.useLocalMocks && !deps.config.hasRemoteBaseUrl) {
      setState(() {
        _errorMessage =
            'Set an HTTPS API_BASE_URL in Server Settings or enable Local Mock Mode.';
        _showServerSettings = true;
      });
      return;
    }

    setState(() {
      _isSubmitting = true;
      _errorMessage = null;
    });

    try {
      final response = await deps.authService.login(
        email: _emailController.text.trim(),
        password: _passwordController.text,
      );
      deps.session.setAuthenticated(response.user);
      if (mounted) {
        Navigator.of(context).pushReplacementNamed(AppRoutes.home);
      }
    } on ApiError catch (e) {
      if (mounted) {
        setState(() => _errorMessage = e.message);
      }
    } catch (_) {
      if (mounted) {
        setState(() {
          _errorMessage = 'Unable to sign in right now. Please try again.';
        });
      }
    } finally {
      if (mounted) {
        setState(() => _isSubmitting = false);
      }
    }
  }

  Future<void> _toggleMockMode(bool useLocalMocks) async {
    final deps = AppScope.of(context);
    final url = _serverUrlController.text.trim();
    if (!useLocalMocks && url.isNotEmpty && !url.startsWith('https://')) {
      setState(() {
        _errorMessage = 'API_BASE_URL must use HTTPS.';
      });
      return;
    }
    await deps.switchEnvironment(
      useLocalMocks: useLocalMocks,
      remoteBaseUrl: url.isNotEmpty ? url : null,
    );
    if (mounted) {
      setState(() => _errorMessage = null);
    }
  }

  @override
  Widget build(BuildContext context) {
    final deps = AppScope.of(context);
    final theme = Theme.of(context);

    return Scaffold(
      body: SafeArea(
        child: Column(
          children: [
            const MockModeBanner(),
            Expanded(
              child: Center(
                child: SingleChildScrollView(
                  padding: const EdgeInsets.all(24),
                  child: ConstrainedBox(
                    constraints: const BoxConstraints(maxWidth: 420),
                    child: Form(
                      key: _formKey,
                      child: Column(
                        crossAxisAlignment: CrossAxisAlignment.stretch,
                        children: [
                          Icon(
                            Icons.sports_soccer,
                            size: 56,
                            color: theme.colorScheme.primary,
                          ),
                          const SizedBox(height: 12),
                          Text(
                            'Player Verification',
                            textAlign: TextAlign.center,
                            style: theme.textTheme.headlineSmall?.copyWith(
                              fontWeight: FontWeight.w700,
                            ),
                          ),
                          const SizedBox(height: 4),
                          Text(
                            'Sign in with your tournament staff account',
                            textAlign: TextAlign.center,
                            style: theme.textTheme.bodyMedium?.copyWith(
                              color: theme.colorScheme.onSurfaceVariant,
                            ),
                          ),
                          const SizedBox(height: 24),
                          if (_errorMessage != null) ...[
                            Container(
                              padding: const EdgeInsets.all(12),
                              decoration: BoxDecoration(
                                color: theme.colorScheme.errorContainer,
                                borderRadius: BorderRadius.circular(12),
                              ),
                              child: Text(
                                _errorMessage!,
                                style: TextStyle(
                                  color: theme.colorScheme.onErrorContainer,
                                ),
                              ),
                            ),
                            const SizedBox(height: 16),
                          ],
                          TextFormField(
                            controller: _emailController,
                            keyboardType: TextInputType.emailAddress,
                            autofillHints: const [AutofillHints.email],
                            decoration: const InputDecoration(
                              labelText: 'Email',
                              prefixIcon: Icon(Icons.email_outlined),
                            ),
                            validator: (v) => (v == null || v.trim().isEmpty)
                                ? 'Enter your email'
                                : null,
                          ),
                          const SizedBox(height: 14),
                          TextFormField(
                            controller: _passwordController,
                            obscureText: _obscurePassword,
                            autofillHints: const [AutofillHints.password],
                            decoration: InputDecoration(
                              labelText: 'Password',
                              prefixIcon: const Icon(Icons.lock_outline),
                              suffixIcon: IconButton(
                                onPressed: () => setState(
                                  () => _obscurePassword = !_obscurePassword,
                                ),
                                icon: Icon(
                                  _obscurePassword
                                      ? Icons.visibility_outlined
                                      : Icons.visibility_off_outlined,
                                ),
                              ),
                            ),
                            validator: (v) => (v == null || v.isEmpty)
                                ? 'Enter your password'
                                : null,
                          ),
                          const SizedBox(height: 20),
                          FilledButton(
                            onPressed: (_isSubmitting || _isRestoringSession)
                                ? null
                                : _submit,
                            style: FilledButton.styleFrom(
                              padding: const EdgeInsets.symmetric(vertical: 15),
                            ),
                            child: (_isSubmitting || _isRestoringSession)
                                ? const SizedBox(
                                    height: 20,
                                    width: 20,
                                    child: CircularProgressIndicator(
                                      strokeWidth: 2,
                                    ),
                                  )
                                : const Text('Sign In'),
                          ),
                          const SizedBox(height: 16),
                          if (deps.useLocalMocks)
                            Text(
                              'Local mock tip: start email with admin@, registrar@, or referee@',
                              textAlign: TextAlign.center,
                              style: theme.textTheme.bodySmall?.copyWith(
                                color: theme.colorScheme.onSurfaceVariant,
                              ),
                            ),
                          const SizedBox(height: 12),
                          TextButton.icon(
                            onPressed: () => setState(
                              () => _showServerSettings = !_showServerSettings,
                            ),
                            icon: Icon(
                              _showServerSettings
                                  ? Icons.expand_less
                                  : Icons.settings_outlined,
                            ),
                            label: const Text('API Mode & Server Settings'),
                          ),
                          if (_showServerSettings)
                            Card(
                              child: Padding(
                                padding: const EdgeInsets.all(14),
                                child: Column(
                                  crossAxisAlignment: CrossAxisAlignment.stretch,
                                  children: [
                                    SwitchListTile(
                                      contentPadding: EdgeInsets.zero,
                                      title: const Text('Use local in-app mocks'),
                                      subtitle: Text(
                                        deps.useLocalMocks
                                            ? 'Using synthetic offline data'
                                            : 'Connected to remote HTTPS API',
                                      ),
                                      value: deps.useLocalMocks,
                                      onChanged: _toggleMockMode,
                                    ),
                                    const SizedBox(height: 8),
                                    TextField(
                                      controller: _serverUrlController,
                                      decoration: const InputDecoration(
                                        labelText: 'Remote HTTPS API URL',
                                        hintText:
                                            'https://your-service.onrender.com',
                                      ),
                                    ),
                                    const SizedBox(height: 10),
                                    OutlinedButton(
                                      onPressed: () => _toggleMockMode(false),
                                      child: const Text(
                                        'Connect to Remote Server',
                                      ),
                                    ),
                                  ],
                                ),
                              ),
                            ),
                        ],
                      ),
                    ),
                  ),
                ),
              ),
            ),
          ],
        ),
      ),
    );
  }
}
