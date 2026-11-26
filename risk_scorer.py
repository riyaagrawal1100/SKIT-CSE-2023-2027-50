from typing import Dict, Any, Optional

class RiskScorer:
    """
    Computes a calibrated 0-100 risk score and categorises transaction into:
    LOW, MEDIUM, HIGH, or CRITICAL.
    """
    def __init__(
        self,
        model_weight: float = 0.65,
        behavioural_weight: float = 0.35,
        low_threshold: float = 30.0,
        medium_threshold: float = 60.0,
        high_threshold: float = 85.0
    ):
        self.model_weight = model_weight
        self.behavioural_weight = behavioural_weight
        self.low_threshold = low_threshold
        self.medium_threshold = medium_threshold
        self.high_threshold = high_threshold

    def calculate_risk_score(
        self,
        fraud_probability: float,
        behavioural_score: float,
        triggered_severities: Optional[list] = None
    ) -> Dict[str, Any]:
        """
        Combines model probability (0-1) and behavioural score (0-100)
        using transparent linear weighting with anomaly boosters.
        """
        fraud_prob = max(0.0, min(1.0, float(fraud_probability)))
        beh_score = max(0.0, min(100.0, float(behavioural_score)))
        model_score = fraud_prob * 100.0

        # Base composite calculation
        base_score = (self.model_weight * model_score) + (self.behavioural_weight * beh_score)

        # Critical severity booster (if behavioural engine found critical physical anomaly)
        severities = triggered_severities or []
        booster = 0.0
        if "CRITICAL" in severities:
            booster = 12.0
        elif "HIGH" in severities and base_score > 40.0:
            booster = 6.0

        composite_score = round(min(100.0, max(0.0, base_score + booster)), 1)

        # Risk categorization
        if composite_score >= self.high_threshold:
            category = "CRITICAL"
            badge_color = "red"
            recommendation = "Immediate Hold: Alert flagged for priority security investigation."
        elif composite_score >= self.medium_threshold:
            category = "HIGH"
            badge_color = "amber"
            recommendation = "Step-up Authentication / Analyst Review Recommended."
        elif composite_score >= self.low_threshold:
            category = "MEDIUM"
            badge_color = "yellow"
            recommendation = "Monitor: Moderate deviation from normal baseline."
        else:
            category = "LOW"
            badge_color = "emerald"
            recommendation = "Standard Processing: Transaction within expected risk parameters."

        return {
            "risk_score": composite_score,
            "risk_category": category,
            "badge_color": badge_color,
            "recommendation": recommendation,
            "components": {
                "model_probability": round(fraud_prob, 4),
                "model_risk_contribution": round(self.model_weight * model_score, 1),
                "behavioural_score": round(beh_score, 1),
                "behavioural_risk_contribution": round(self.behavioural_weight * beh_score, 1),
                "anomaly_booster": round(booster, 1),
                "formula": f"({self.model_weight} * P_model*100) + ({self.behavioural_weight} * Score_beh) + Booster"
            }
        }
