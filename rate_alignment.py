from models import RateAnalysis

def analyze_rate(job_description: str) -> RateAnalysis:
    """Analyze rate alignment."""
    # Simplified: assume market median
    market_median = 120000  # $120k
    candidate_expected = None  # Not provided
    vendor_margin = 0.1  # 10%
    alignment_score = 85  # Placeholder
    label = "Slightly Misaligned" if alignment_score < 90 else "Aligned"

    return RateAnalysis(
        market_median=market_median,
        candidate_expected=candidate_expected,
        vendor_margin=vendor_margin,
        alignment_score=alignment_score,
        label=label
    )