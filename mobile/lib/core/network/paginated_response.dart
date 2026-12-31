/// Generic cursor-paginated API response matching:
/// ```json
/// { "items": [], "next_cursor": null }
/// ```
class PaginatedResponse<T> {
  const PaginatedResponse({
    required this.items,
    this.nextCursor,
  });

  final List<T> items;
  final String? nextCursor;

  bool get hasMore => nextCursor != null && nextCursor!.isNotEmpty;

  factory PaginatedResponse.fromJson(
    Map<String, dynamic> json,
    T Function(Map<String, dynamic> item) fromItem,
  ) {
    final rawItems = json['items'] as List<dynamic>? ?? const [];
    return PaginatedResponse<T>(
      items: rawItems
          .map((e) => fromItem(Map<String, dynamic>.from(e as Map)))
          .toList(),
      nextCursor: json['next_cursor'] as String?,
    );
  }
}

/// Builds `?limit=...&cursor=...` query parameters enforcing the API max limit.
Map<String, dynamic> buildPaginationQuery({
  int limit = 20,
  String? cursor,
  int maxLimit = 100,
  Map<String, dynamic>? extra,
}) {
  final clamped = limit.clamp(1, maxLimit);
  final query = <String, dynamic>{
    'limit': clamped,
    if (cursor != null && cursor.isNotEmpty) 'cursor': cursor,
    ...?extra,
  };
  return query;
}
