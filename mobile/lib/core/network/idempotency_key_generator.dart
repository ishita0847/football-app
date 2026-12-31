import 'package:uuid/uuid.dart';

/// Generates UUID v4 idempotency keys once per user action.
///
/// Reuse the same key across automatic and manual retries of the same request;
/// create a new key only when the user starts a brand-new action (for example,
/// retaking a photo or re-running a failed verification).
class IdempotencyKeyGenerator {
  const IdempotencyKeyGenerator([Uuid? uuid]) : _uuid = uuid ?? const Uuid();

  final Uuid _uuid;

  String nextKey() => _uuid.v4();
}
