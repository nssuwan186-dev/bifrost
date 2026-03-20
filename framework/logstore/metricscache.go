package logstore

import (
	"math"
	"sort"
	"strconv"
	"strings"
	"sync"
	"sync/atomic"
	"time"

	"gorm.io/gorm"
)

const (
	defaultRetention         = 60 * 24 * time.Hour // 60 days
	metricsCacheCleanupInterval = 1 * time.Hour
)

// MetricBucket stores pre-aggregated metrics for one day and one unique
// combination of dimension values. Dashboard queries iterate matching buckets
// instead of scanning the (very large) logs table.
// For sub-day granularity (hourly histograms etc.), the cache returns CanServe=false
// and the query falls back to the database.
type MetricBucket struct {
	// Dimensions
	Hour          int64 // unix seconds, truncated to day (named Hour for historical reasons)
	Provider      string
	Model         string
	Status        string
	ObjectType    string
	SelectedKeyID string
	VirtualKeyID  string
	RoutingRuleID string
	RoutingEngine string
	Stream        bool

	// Measures (atomic-safe via cache mutex)
	Count               int64
	SuccessCount        int64
	ErrorCount          int64
	TotalLatency        float64
	TotalTokens         int64
	TotalPromptTokens   int64
	TotalCompletionTokens int64
	TotalCachedReadTokens int64
	TotalCost           float64

	// Latency distribution for approximate percentile computation.
	// Fixed bins: [0,10), [10,25), [25,50), [50,100), [100,250),
	//             [250,500), [500,1000), [1000,2500), [2500,5000), [5000,+∞)
	LatencyBins [latencyBinCount]int64
}

const latencyBinCount = 10

// latencyBinEdges defines the upper bound (exclusive) of each bin in ms.
// The last bin captures everything >= 5000ms.
var latencyBinEdges = [latencyBinCount]float64{
	10, 25, 50, 100, 250, 500, 1000, 2500, 5000, math.MaxFloat64,
}

// latencyBinMidpoints are used for percentile interpolation within a bin.
var latencyBinMidpoints = [latencyBinCount]float64{
	5, 17.5, 37.5, 75, 175, 375, 750, 1750, 3750, 7500,
}

func latencyBinIndex(latencyMs float64) int {
	for i, edge := range latencyBinEdges {
		if latencyMs < edge {
			return i
		}
	}
	return latencyBinCount - 1
}

// MetricsCache maintains pre-aggregated hourly metric buckets in memory.
// It is updated on every log insert and queried by dashboard endpoints.
type MetricsCache struct {
	mu        sync.RWMutex
	buckets   map[string]*MetricBucket
	retention time.Duration
	ready     atomic.Bool
	stopCh    chan struct{}
	stopOnce  sync.Once
}

// NewMetricsCache creates a new metrics cache with the given retention window.
func NewMetricsCache(retention time.Duration) *MetricsCache {
	if retention <= 0 {
		retention = defaultRetention
	}
	mc := &MetricsCache{
		buckets:   make(map[string]*MetricBucket),
		retention: retention,
		stopCh:    make(chan struct{}),
	}
	go mc.cleanupLoop()
	return mc
}

// Close stops the background cleanup goroutine.
func (mc *MetricsCache) Close() {
	mc.stopOnce.Do(func() { close(mc.stopCh) })
}

// IsReady returns true once the initial backfill has completed.
func (mc *MetricsCache) IsReady() bool {
	return mc.ready.Load()
}

// bucketKey builds the map key for a bucket from its dimensions.
func bucketKey(hour int64, provider, model, status, objectType, selectedKeyID, virtualKeyID, routingRuleID string) string {
	var b strings.Builder
	b.Grow(200)
	b.WriteString(strconv.FormatInt(hour, 10))
	b.WriteByte(':')
	b.WriteString(provider)
	b.WriteByte(':')
	b.WriteString(model)
	b.WriteByte(':')
	b.WriteString(status)
	b.WriteByte(':')
	b.WriteString(objectType)
	b.WriteByte(':')
	b.WriteString(selectedKeyID)
	b.WriteByte(':')
	b.WriteString(virtualKeyID)
	b.WriteByte(':')
	b.WriteString(routingRuleID)
	return b.String()
}

// Record adds a log entry's metrics to the appropriate hourly bucket.
// Safe for concurrent use.
func (mc *MetricsCache) Record(log *Log) {
	hour := log.Timestamp.UTC().Truncate(24 * time.Hour).Unix()
	virtualKeyID := ""
	if log.VirtualKeyID != nil {
		virtualKeyID = *log.VirtualKeyID
	}
	routingRuleID := ""
	if log.RoutingRuleID != nil {
		routingRuleID = *log.RoutingRuleID
	}
	routingEngine := ""
	if log.RoutingEnginesUsedStr != nil {
		routingEngine = *log.RoutingEnginesUsedStr
	}

	key := bucketKey(hour, log.Provider, log.Model, log.Status, log.Object, log.SelectedKeyID, virtualKeyID, routingRuleID)

	latency := 0.0
	if log.Latency != nil {
		latency = *log.Latency
	}
	cost := 0.0
	if log.Cost != nil {
		cost = *log.Cost
	}

	mc.mu.Lock()
	b, ok := mc.buckets[key]
	if !ok {
		b = &MetricBucket{
			Hour:          hour,
			Provider:      log.Provider,
			Model:         log.Model,
			Status:        log.Status,
			ObjectType:    log.Object,
			SelectedKeyID: log.SelectedKeyID,
			VirtualKeyID:  virtualKeyID,
			RoutingRuleID: routingRuleID,
			RoutingEngine: routingEngine,
			Stream:        log.Stream,
		}
		mc.buckets[key] = b
	}
	b.Count++
	if log.Status == "success" {
		b.SuccessCount++
	} else if log.Status == "error" {
		b.ErrorCount++
	}
	b.TotalLatency += latency
	if latency > 0 {
		b.LatencyBins[latencyBinIndex(latency)]++
	}
	b.TotalTokens += int64(log.TotalTokens)
	b.TotalPromptTokens += int64(log.PromptTokens)
	b.TotalCompletionTokens += int64(log.CompletionTokens)
	b.TotalCachedReadTokens += int64(log.CachedReadTokens)
	b.TotalCost += cost
	mc.mu.Unlock()
}

// CanServe returns true if the query can be answered from the cache.
// Advanced filters (content search, metadata, numeric ranges) require
// per-row data and must fall back to the database.
func (mc *MetricsCache) CanServe(filters SearchFilters) bool {
	if !mc.ready.Load() {
		return false
	}
	if filters.ContentSearch != "" ||
		len(filters.MetadataFilters) > 0 ||
		filters.MinLatency != nil || filters.MaxLatency != nil ||
		filters.MinTokens != nil || filters.MaxTokens != nil ||
		filters.MinCost != nil || filters.MaxCost != nil ||
		filters.MissingCostOnly {
		return false
	}
	if filters.StartTime != nil {
		cutoff := time.Now().Add(-mc.retention)
		if filters.StartTime.Before(cutoff) {
			return false
		}
	}
	return true
}

// CanServeHistogram is like CanServe but also checks that the requested
// bucket size is >= 1 day (86400s). Sub-day granularity falls back to DB.
func (mc *MetricsCache) CanServeHistogram(filters SearchFilters, bucketSizeSeconds int64) bool {
	return bucketSizeSeconds >= 86400 && mc.CanServe(filters)
}

// matchesFilters checks whether a bucket matches the given search filters.
func matchesFilters(b *MetricBucket, f SearchFilters) bool {
	if f.StartTime != nil && b.Hour < f.StartTime.UTC().Truncate(24*time.Hour).Unix() {
		return false
	}
	if f.EndTime != nil && b.Hour > f.EndTime.Unix() {
		return false
	}
	if len(f.Providers) > 0 && !containsStr(f.Providers, b.Provider) {
		return false
	}
	if len(f.Models) > 0 && !containsStr(f.Models, b.Model) {
		return false
	}
	if len(f.Status) > 0 && !containsStr(f.Status, b.Status) {
		return false
	}
	if len(f.Objects) > 0 && !containsStr(f.Objects, b.ObjectType) {
		return false
	}
	if len(f.SelectedKeyIDs) > 0 && !containsStr(f.SelectedKeyIDs, b.SelectedKeyID) {
		return false
	}
	if len(f.VirtualKeyIDs) > 0 && !containsStr(f.VirtualKeyIDs, b.VirtualKeyID) {
		return false
	}
	if len(f.RoutingRuleIDs) > 0 && !containsStr(f.RoutingRuleIDs, b.RoutingRuleID) {
		return false
	}
	if len(f.RoutingEngineUsed) > 0 {
		matched := false
		for _, eng := range f.RoutingEngineUsed {
			if strings.Contains(b.RoutingEngine, eng) {
				matched = true
				break
			}
		}
		if !matched {
			return false
		}
	}
	return true
}

func containsStr(haystack []string, needle string) bool {
	for _, s := range haystack {
		if s == needle {
			return true
		}
	}
	return false
}

// ---------------------------------------------------------------------------
// Query methods
// ---------------------------------------------------------------------------

// Count returns the total number of logs matching the filters.
func (mc *MetricsCache) Count(filters SearchFilters) int64 {
	mc.mu.RLock()
	defer mc.mu.RUnlock()
	var total int64
	for _, b := range mc.buckets {
		if matchesFilters(b, filters) {
			total += b.Count
		}
	}
	return total
}

// GetStats computes SearchStats from cached buckets.
func (mc *MetricsCache) GetStats(filters SearchFilters) *SearchStats {
	mc.mu.RLock()
	defer mc.mu.RUnlock()

	var totalCount, successCount, totalTokens int64
	var totalLatency, totalCost float64

	for _, b := range mc.buckets {
		if !matchesFilters(b, filters) {
			continue
		}
		totalCount += b.Count
		successCount += b.SuccessCount
		totalLatency += b.TotalLatency
		totalTokens += b.TotalTokens
		totalCost += b.TotalCost
	}

	var successRate, avgLatency float64
	if totalCount > 0 {
		successRate = float64(successCount) / float64(totalCount) * 100
		avgLatency = totalLatency / float64(totalCount)
	}

	return &SearchStats{
		TotalRequests:  totalCount,
		SuccessRate:    successRate,
		AverageLatency: avgLatency,
		TotalTokens:    totalTokens,
		TotalCost:      totalCost,
	}
}

// GetHistogram builds a time-bucketed request count histogram from cache.
func (mc *MetricsCache) GetHistogram(filters SearchFilters, bucketSizeSeconds int64) *HistogramResult {
	if bucketSizeSeconds <= 0 {
		bucketSizeSeconds = 3600
	}

	type agg struct {
		total, success, errCount int64
	}

	mc.mu.RLock()
	grouped := make(map[int64]*agg)
	for _, b := range mc.buckets {
		if !matchesFilters(b, filters) {
			continue
		}
		// Only include success and error (matching DB query behavior)
		if b.Status != "success" && b.Status != "error" {
			continue
		}
		ts := (b.Hour / bucketSizeSeconds) * bucketSizeSeconds
		a, ok := grouped[ts]
		if !ok {
			a = &agg{}
			grouped[ts] = a
		}
		a.total += b.Count
		a.success += b.SuccessCount
		a.errCount += b.ErrorCount
	}
	mc.mu.RUnlock()

	allTimestamps := generateBucketTimestamps(filters.StartTime, filters.EndTime, bucketSizeSeconds)
	buckets := make([]HistogramBucket, 0, len(allTimestamps))
	for _, ts := range allTimestamps {
		bucket := HistogramBucket{Timestamp: time.Unix(ts, 0).UTC()}
		if a, ok := grouped[ts]; ok {
			bucket.Count = a.total
			bucket.Success = a.success
			bucket.Error = a.errCount
		}
		buckets = append(buckets, bucket)
	}

	return &HistogramResult{
		Buckets:           buckets,
		BucketSizeSeconds: bucketSizeSeconds,
	}
}

// GetTokenHistogram builds a time-bucketed token usage histogram from cache.
func (mc *MetricsCache) GetTokenHistogram(filters SearchFilters, bucketSizeSeconds int64) *TokenHistogramResult {
	if bucketSizeSeconds <= 0 {
		bucketSizeSeconds = 3600
	}

	type agg struct {
		prompt, completion, total, cached int64
	}

	mc.mu.RLock()
	grouped := make(map[int64]*agg)
	for _, b := range mc.buckets {
		if !matchesFilters(b, filters) {
			continue
		}
		ts := (b.Hour / bucketSizeSeconds) * bucketSizeSeconds
		a, ok := grouped[ts]
		if !ok {
			a = &agg{}
			grouped[ts] = a
		}
		a.prompt += b.TotalPromptTokens
		a.completion += b.TotalCompletionTokens
		a.total += b.TotalTokens
		a.cached += b.TotalCachedReadTokens
	}
	mc.mu.RUnlock()

	allTimestamps := generateBucketTimestamps(filters.StartTime, filters.EndTime, bucketSizeSeconds)
	buckets := make([]TokenHistogramBucket, 0, len(allTimestamps))
	for _, ts := range allTimestamps {
		bucket := TokenHistogramBucket{Timestamp: time.Unix(ts, 0).UTC()}
		if a, ok := grouped[ts]; ok {
			bucket.PromptTokens = a.prompt
			bucket.CompletionTokens = a.completion
			bucket.TotalTokens = a.total
			bucket.CachedReadTokens = a.cached
		}
		buckets = append(buckets, bucket)
	}
	return &TokenHistogramResult{Buckets: buckets, BucketSizeSeconds: bucketSizeSeconds}
}

// GetCostHistogram builds a time-bucketed cost histogram with model breakdown.
func (mc *MetricsCache) GetCostHistogram(filters SearchFilters, bucketSizeSeconds int64) *CostHistogramResult {
	if bucketSizeSeconds <= 0 {
		bucketSizeSeconds = 3600
	}

	type agg struct {
		totalCost float64
		byModel   map[string]float64
	}

	modelsSet := make(map[string]struct{})

	mc.mu.RLock()
	grouped := make(map[int64]*agg)
	for _, b := range mc.buckets {
		if !matchesFilters(b, filters) {
			continue
		}
		ts := (b.Hour / bucketSizeSeconds) * bucketSizeSeconds
		a, ok := grouped[ts]
		if !ok {
			a = &agg{byModel: make(map[string]float64)}
			grouped[ts] = a
		}
		a.totalCost += b.TotalCost
		a.byModel[b.Model] += b.TotalCost
		modelsSet[b.Model] = struct{}{}
	}
	mc.mu.RUnlock()

	allTimestamps := generateBucketTimestamps(filters.StartTime, filters.EndTime, bucketSizeSeconds)
	buckets := make([]CostHistogramBucket, 0, len(allTimestamps))
	for _, ts := range allTimestamps {
		bucket := CostHistogramBucket{
			Timestamp: time.Unix(ts, 0).UTC(),
			ByModel:   make(map[string]float64),
		}
		if a, ok := grouped[ts]; ok {
			bucket.TotalCost = a.totalCost
			bucket.ByModel = a.byModel
		}
		buckets = append(buckets, bucket)
	}

	models := sortedKeys(modelsSet)
	return &CostHistogramResult{Buckets: buckets, BucketSizeSeconds: bucketSizeSeconds, Models: models}
}

// GetModelHistogram builds a time-bucketed model usage histogram.
func (mc *MetricsCache) GetModelHistogram(filters SearchFilters, bucketSizeSeconds int64) *ModelHistogramResult {
	if bucketSizeSeconds <= 0 {
		bucketSizeSeconds = 3600
	}

	type modelAgg struct {
		total, success, errCount int64
	}
	type bucketAgg struct {
		byModel map[string]*modelAgg
	}

	modelsSet := make(map[string]struct{})

	mc.mu.RLock()
	grouped := make(map[int64]*bucketAgg)
	for _, b := range mc.buckets {
		if !matchesFilters(b, filters) {
			continue
		}
		if b.Status != "success" && b.Status != "error" {
			continue
		}
		ts := (b.Hour / bucketSizeSeconds) * bucketSizeSeconds
		ba, ok := grouped[ts]
		if !ok {
			ba = &bucketAgg{byModel: make(map[string]*modelAgg)}
			grouped[ts] = ba
		}
		ma, ok := ba.byModel[b.Model]
		if !ok {
			ma = &modelAgg{}
			ba.byModel[b.Model] = ma
		}
		ma.total += b.Count
		ma.success += b.SuccessCount
		ma.errCount += b.ErrorCount
		modelsSet[b.Model] = struct{}{}
	}
	mc.mu.RUnlock()

	allTimestamps := generateBucketTimestamps(filters.StartTime, filters.EndTime, bucketSizeSeconds)
	buckets := make([]ModelHistogramBucket, 0, len(allTimestamps))
	for _, ts := range allTimestamps {
		bucket := ModelHistogramBucket{
			Timestamp: time.Unix(ts, 0).UTC(),
			ByModel:   make(map[string]ModelUsageStats),
		}
		if ba, ok := grouped[ts]; ok {
			for model, ma := range ba.byModel {
				bucket.ByModel[model] = ModelUsageStats{
					Total:   ma.total,
					Success: ma.success,
					Error:   ma.errCount,
				}
			}
		}
		buckets = append(buckets, bucket)
	}

	models := sortedKeys(modelsSet)
	return &ModelHistogramResult{Buckets: buckets, BucketSizeSeconds: bucketSizeSeconds, Models: models}
}

// GetProviderCostHistogram builds a time-bucketed cost histogram with provider breakdown.
func (mc *MetricsCache) GetProviderCostHistogram(filters SearchFilters, bucketSizeSeconds int64) *ProviderCostHistogramResult {
	if bucketSizeSeconds <= 0 {
		bucketSizeSeconds = 3600
	}

	providersSet := make(map[string]struct{})

	mc.mu.RLock()
	type agg struct {
		totalCost  float64
		byProvider map[string]float64
	}
	grouped := make(map[int64]*agg)
	for _, b := range mc.buckets {
		if !matchesFilters(b, filters) {
			continue
		}
		ts := (b.Hour / bucketSizeSeconds) * bucketSizeSeconds
		a, ok := grouped[ts]
		if !ok {
			a = &agg{byProvider: make(map[string]float64)}
			grouped[ts] = a
		}
		a.totalCost += b.TotalCost
		a.byProvider[b.Provider] += b.TotalCost
		providersSet[b.Provider] = struct{}{}
	}
	mc.mu.RUnlock()

	allTimestamps := generateBucketTimestamps(filters.StartTime, filters.EndTime, bucketSizeSeconds)
	buckets := make([]ProviderCostHistogramBucket, 0, len(allTimestamps))
	for _, ts := range allTimestamps {
		bucket := ProviderCostHistogramBucket{
			Timestamp:  time.Unix(ts, 0).UTC(),
			ByProvider: make(map[string]float64),
		}
		if a, ok := grouped[ts]; ok {
			bucket.TotalCost = a.totalCost
			bucket.ByProvider = a.byProvider
		}
		buckets = append(buckets, bucket)
	}

	providers := sortedKeys(providersSet)
	return &ProviderCostHistogramResult{Buckets: buckets, BucketSizeSeconds: bucketSizeSeconds, Providers: providers}
}

// GetProviderTokenHistogram builds a time-bucketed token histogram with provider breakdown.
func (mc *MetricsCache) GetProviderTokenHistogram(filters SearchFilters, bucketSizeSeconds int64) *ProviderTokenHistogramResult {
	if bucketSizeSeconds <= 0 {
		bucketSizeSeconds = 3600
	}

	providersSet := make(map[string]struct{})

	type provAgg struct {
		prompt, completion, total int64
	}
	type bucketAgg struct {
		byProvider map[string]*provAgg
	}

	mc.mu.RLock()
	grouped := make(map[int64]*bucketAgg)
	for _, b := range mc.buckets {
		if !matchesFilters(b, filters) {
			continue
		}
		ts := (b.Hour / bucketSizeSeconds) * bucketSizeSeconds
		ba, ok := grouped[ts]
		if !ok {
			ba = &bucketAgg{byProvider: make(map[string]*provAgg)}
			grouped[ts] = ba
		}
		pa, ok := ba.byProvider[b.Provider]
		if !ok {
			pa = &provAgg{}
			ba.byProvider[b.Provider] = pa
		}
		pa.prompt += b.TotalPromptTokens
		pa.completion += b.TotalCompletionTokens
		pa.total += b.TotalTokens
		providersSet[b.Provider] = struct{}{}
	}
	mc.mu.RUnlock()

	allTimestamps := generateBucketTimestamps(filters.StartTime, filters.EndTime, bucketSizeSeconds)
	buckets := make([]ProviderTokenHistogramBucket, 0, len(allTimestamps))
	for _, ts := range allTimestamps {
		bucket := ProviderTokenHistogramBucket{
			Timestamp:  time.Unix(ts, 0).UTC(),
			ByProvider: make(map[string]ProviderTokenStats),
		}
		if ba, ok := grouped[ts]; ok {
			for prov, pa := range ba.byProvider {
				bucket.ByProvider[prov] = ProviderTokenStats{
					PromptTokens:     pa.prompt,
					CompletionTokens: pa.completion,
					TotalTokens:      pa.total,
				}
			}
		}
		buckets = append(buckets, bucket)
	}

	providers := sortedKeys(providersSet)
	return &ProviderTokenHistogramResult{Buckets: buckets, BucketSizeSeconds: bucketSizeSeconds, Providers: providers}
}

// percentileFromBins estimates a percentile from aggregated latency histogram bins.
// p is in [0, 1] (e.g. 0.90 for P90).
func percentileFromBins(bins [latencyBinCount]int64, total int64, p float64) float64 {
	if total == 0 {
		return 0
	}
	target := int64(math.Ceil(float64(total) * p))
	var cumulative int64
	for i, count := range bins {
		cumulative += count
		if cumulative >= target {
			// Interpolate within the bin
			return latencyBinMidpoints[i]
		}
	}
	return latencyBinMidpoints[latencyBinCount-1]
}

// mergeBins adds src bins into dst.
func mergeBins(dst *[latencyBinCount]int64, src [latencyBinCount]int64) {
	for i := range src {
		dst[i] += src[i]
	}
}

// GetLatencyHistogram builds a time-bucketed latency percentile histogram from cache.
func (mc *MetricsCache) GetLatencyHistogram(filters SearchFilters, bucketSizeSeconds int64) *LatencyHistogramResult {
	if bucketSizeSeconds <= 0 {
		bucketSizeSeconds = 3600
	}

	type agg struct {
		totalLatency float64
		count        int64
		bins         [latencyBinCount]int64
	}

	mc.mu.RLock()
	grouped := make(map[int64]*agg)
	for _, b := range mc.buckets {
		if !matchesFilters(b, filters) {
			continue
		}
		ts := (b.Hour / bucketSizeSeconds) * bucketSizeSeconds
		a, ok := grouped[ts]
		if !ok {
			a = &agg{}
			grouped[ts] = a
		}
		a.totalLatency += b.TotalLatency
		a.count += b.Count
		mergeBins(&a.bins, b.LatencyBins)
	}
	mc.mu.RUnlock()

	allTimestamps := generateBucketTimestamps(filters.StartTime, filters.EndTime, bucketSizeSeconds)
	buckets := make([]LatencyHistogramBucket, 0, len(allTimestamps))
	for _, ts := range allTimestamps {
		bucket := LatencyHistogramBucket{Timestamp: time.Unix(ts, 0).UTC()}
		if a, ok := grouped[ts]; ok && a.count > 0 {
			bucket.AvgLatency = a.totalLatency / float64(a.count)
			bucket.P90Latency = percentileFromBins(a.bins, a.count, 0.90)
			bucket.P95Latency = percentileFromBins(a.bins, a.count, 0.95)
			bucket.P99Latency = percentileFromBins(a.bins, a.count, 0.99)
			bucket.TotalRequests = a.count
		}
		buckets = append(buckets, bucket)
	}
	return &LatencyHistogramResult{Buckets: buckets, BucketSizeSeconds: bucketSizeSeconds}
}

// GetProviderLatencyHistogram builds a time-bucketed latency histogram with provider breakdown.
func (mc *MetricsCache) GetProviderLatencyHistogram(filters SearchFilters, bucketSizeSeconds int64) *ProviderLatencyHistogramResult {
	if bucketSizeSeconds <= 0 {
		bucketSizeSeconds = 3600
	}

	providersSet := make(map[string]struct{})

	type provAgg struct {
		totalLatency float64
		count        int64
		bins         [latencyBinCount]int64
	}
	type bucketAgg struct {
		byProvider map[string]*provAgg
	}

	mc.mu.RLock()
	grouped := make(map[int64]*bucketAgg)
	for _, b := range mc.buckets {
		if !matchesFilters(b, filters) {
			continue
		}
		ts := (b.Hour / bucketSizeSeconds) * bucketSizeSeconds
		ba, ok := grouped[ts]
		if !ok {
			ba = &bucketAgg{byProvider: make(map[string]*provAgg)}
			grouped[ts] = ba
		}
		pa, ok := ba.byProvider[b.Provider]
		if !ok {
			pa = &provAgg{}
			ba.byProvider[b.Provider] = pa
		}
		pa.totalLatency += b.TotalLatency
		pa.count += b.Count
		mergeBins(&pa.bins, b.LatencyBins)
		providersSet[b.Provider] = struct{}{}
	}
	mc.mu.RUnlock()

	allTimestamps := generateBucketTimestamps(filters.StartTime, filters.EndTime, bucketSizeSeconds)
	buckets := make([]ProviderLatencyHistogramBucket, 0, len(allTimestamps))
	for _, ts := range allTimestamps {
		bucket := ProviderLatencyHistogramBucket{
			Timestamp:  time.Unix(ts, 0).UTC(),
			ByProvider: make(map[string]ProviderLatencyStats),
		}
		if ba, ok := grouped[ts]; ok {
			for prov, pa := range ba.byProvider {
				if pa.count > 0 {
					bucket.ByProvider[prov] = ProviderLatencyStats{
						AvgLatency:    pa.totalLatency / float64(pa.count),
						P90Latency:    percentileFromBins(pa.bins, pa.count, 0.90),
						P95Latency:    percentileFromBins(pa.bins, pa.count, 0.95),
						P99Latency:    percentileFromBins(pa.bins, pa.count, 0.99),
						TotalRequests: pa.count,
					}
				}
			}
		}
		buckets = append(buckets, bucket)
	}

	providers := sortedKeys(providersSet)
	return &ProviderLatencyHistogramResult{Buckets: buckets, BucketSizeSeconds: bucketSizeSeconds, Providers: providers}
}

// GetModelRankings builds model rankings from cached buckets.
func (mc *MetricsCache) GetModelRankings(filters SearchFilters) *ModelRankingResult {
	mc.mu.RLock()

	type modelAgg struct {
		provider                                      string
		total, success, errCount                      int64
		totalLatency, totalCost                       float64
		totalTokens, promptTokens, completionTokens   int64
	}

	current := make(map[string]*modelAgg)
	for _, b := range mc.buckets {
		if !matchesFilters(b, filters) {
			continue
		}
		if b.Status != "success" && b.Status != "error" {
			continue
		}
		ma, ok := current[b.Model]
		if !ok {
			ma = &modelAgg{provider: b.Provider}
			current[b.Model] = ma
		}
		ma.total += b.Count
		ma.success += b.SuccessCount
		ma.errCount += b.ErrorCount
		ma.totalLatency += b.TotalLatency
		ma.totalCost += b.TotalCost
		ma.totalTokens += b.TotalTokens
		ma.promptTokens += b.TotalPromptTokens
		ma.completionTokens += b.TotalCompletionTokens
	}

	// Build previous-period filters for trend comparison
	var prevFilters SearchFilters
	prevFilters = filters
	if filters.StartTime != nil && filters.EndTime != nil {
		duration := filters.EndTime.Sub(*filters.StartTime)
		prevStart := filters.StartTime.Add(-duration)
		prevEnd := *filters.StartTime
		prevFilters.StartTime = &prevStart
		prevFilters.EndTime = &prevEnd
	}

	previous := make(map[string]*modelAgg)
	for _, b := range mc.buckets {
		if !matchesFilters(b, prevFilters) {
			continue
		}
		if b.Status != "success" && b.Status != "error" {
			continue
		}
		ma, ok := previous[b.Model]
		if !ok {
			ma = &modelAgg{provider: b.Provider}
			previous[b.Model] = ma
		}
		ma.total += b.Count
		ma.success += b.SuccessCount
		ma.totalLatency += b.TotalLatency
		ma.totalCost += b.TotalCost
		ma.totalTokens += b.TotalTokens
		ma.promptTokens += b.TotalPromptTokens
		ma.completionTokens += b.TotalCompletionTokens
	}
	mc.mu.RUnlock()

	rankings := make([]ModelRankingWithTrend, 0, len(current))
	for model, ma := range current {
		var avgLatency, successRate float64
		if ma.total > 0 {
			avgLatency = ma.totalLatency / float64(ma.total)
			successRate = float64(ma.success) / float64(ma.total) * 100
		}
		entry := ModelRankingEntry{
			Model:         model,
			Provider:      ma.provider,
			TotalRequests: ma.total,
			SuccessCount:  ma.success,
			SuccessRate:   successRate,
			TotalTokens:   ma.totalTokens,
			TotalCost:     ma.totalCost,
			AvgLatency:    avgLatency,
		}
		trend := ModelRankingWithTrend{ModelRankingEntry: entry}
		if prev, ok := previous[model]; ok && prev.total > 0 {
			prevAvg := prev.totalLatency / float64(prev.total)
			prevSuccessRate := float64(prev.success) / float64(prev.total) * 100
			_ = prevSuccessRate // available if needed
			trend.Trend = ModelRankingTrend{
				HasPreviousPeriod: true,
				RequestsTrend:     trendPercent(float64(ma.total), float64(prev.total)),
				TokensTrend:       trendPercent(float64(ma.totalTokens), float64(prev.totalTokens)),
				CostTrend:         trendPercent(ma.totalCost, prev.totalCost),
				LatencyTrend:      trendPercent(avgLatency, prevAvg),
			}
		}
		rankings = append(rankings, trend)
	}

	// Sort by total requests descending
	sort.Slice(rankings, func(i, j int) bool {
		return rankings[i].TotalRequests > rankings[j].TotalRequests
	})

	return &ModelRankingResult{Rankings: rankings}
}

// ---------------------------------------------------------------------------
// Backfill
// ---------------------------------------------------------------------------

// Backfill populates the cache from the database on startup. Only reads
// small numeric/varchar columns — no TEXT blobs.
func (mc *MetricsCache) Backfill(db *gorm.DB, retention time.Duration) error {
	cutoff := time.Now().Add(-retention)

	type backfillRow struct {
		Timestamp        time.Time
		Provider         string
		Model            string
		Status           string
		ObjectType       string  `gorm:"column:object_type"`
		SelectedKeyID    string  `gorm:"column:selected_key_id"`
		VirtualKeyID     *string `gorm:"column:virtual_key_id"`
		RoutingRuleID    *string `gorm:"column:routing_rule_id"`
		RoutingEnginesUsed *string `gorm:"column:routing_engines_used"`
		Stream           bool
		Latency          *float64
		PromptTokens     int     `gorm:"column:prompt_tokens"`
		CompletionTokens int     `gorm:"column:completion_tokens"`
		TotalTokens      int     `gorm:"column:total_tokens"`
		CachedReadTokens int     `gorm:"column:cached_read_tokens"`
		Cost             *float64
	}

	const batchSize = 10000
	baseQuery := db.Model(&Log{}).
		Select("timestamp, provider, model, status, object_type, "+
			"selected_key_id, virtual_key_id, routing_rule_id, "+
			"routing_engines_used, stream, "+
			"latency, prompt_tokens, completion_tokens, total_tokens, "+
			"cached_read_tokens, cost").
		Where("timestamp >= ?", cutoff).
		Order("timestamp ASC")

	for offset := 0; ; offset += batchSize {
		var rows []backfillRow
		if err := baseQuery.Offset(offset).Limit(batchSize).Find(&rows).Error; err != nil {
			return err
		}
		if len(rows) == 0 {
			break
		}
		for i := range rows {
			r := &rows[i]
			log := &Log{
				Timestamp:           r.Timestamp,
				Provider:            r.Provider,
				Model:               r.Model,
				Status:              r.Status,
				Object:              r.ObjectType,
				SelectedKeyID:       r.SelectedKeyID,
				VirtualKeyID:        r.VirtualKeyID,
				RoutingRuleID:       r.RoutingRuleID,
				RoutingEnginesUsedStr: r.RoutingEnginesUsed,
				Stream:              r.Stream,
				Latency:             r.Latency,
				PromptTokens:        r.PromptTokens,
				CompletionTokens:    r.CompletionTokens,
				TotalTokens:         r.TotalTokens,
				CachedReadTokens:    r.CachedReadTokens,
				Cost:                r.Cost,
			}
			mc.Record(log)
		}
		if len(rows) < batchSize {
			break
		}
	}

	mc.ready.Store(true)
	return nil
}

// ---------------------------------------------------------------------------
// Cleanup
// ---------------------------------------------------------------------------

func (mc *MetricsCache) cleanupLoop() {
	ticker := time.NewTicker(metricsCacheCleanupInterval)
	defer ticker.Stop()
	for {
		select {
		case <-ticker.C:
			mc.cleanup()
		case <-mc.stopCh:
			return
		}
	}
}

func (mc *MetricsCache) cleanup() {
	cutoff := time.Now().Add(-mc.retention).UTC().Truncate(24 * time.Hour).Unix()
	mc.mu.Lock()
	for key, b := range mc.buckets {
		if b.Hour < cutoff {
			delete(mc.buckets, key)
		}
	}
	mc.mu.Unlock()
}

// BucketCount returns the number of buckets (for logging/diagnostics).
func (mc *MetricsCache) BucketCount() int {
	mc.mu.RLock()
	defer mc.mu.RUnlock()
	return len(mc.buckets)
}

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

func sortedKeys(m map[string]struct{}) []string {
	keys := make([]string, 0, len(m))
	for k := range m {
		keys = append(keys, k)
	}
	sort.Strings(keys)
	return keys
}

func trendPercent(current, previous float64) float64 {
	if previous == 0 {
		if current == 0 {
			return 0
		}
		return 100
	}
	return ((current - previous) / previous) * 100
}
