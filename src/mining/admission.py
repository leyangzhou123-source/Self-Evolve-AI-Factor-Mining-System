class AdmissionRule:
    def __init__(self, train_ic_threshold: float, valid_ic_threshold: float, corr_threshold: float):
        self.train_ic_threshold = train_ic_threshold
        self.valid_ic_threshold = valid_ic_threshold
        self.corr_threshold = corr_threshold

    def admit(self, candidates, library_state):
        approved = []
        for c in candidates:
            evaluation_decision = c.get("evaluation_decision") or {}
            if evaluation_decision.get("status") != "admitted_core":
                continue
            train_ic = c.get("train_ic")
            valid_ic = c.get("valid_ic")
            max_corr = c.get("max_corr", 1.0)
            if (
                train_ic is not None
                and valid_ic is not None
                and train_ic >= self.train_ic_threshold
                and valid_ic >= self.valid_ic_threshold
                and max_corr < self.corr_threshold
            ):
                c["status"] = "admitted_core"
                approved.append(c)
        return approved
