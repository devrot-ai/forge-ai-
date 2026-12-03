# Evaluators API

Reference documentation for performance evaluation.

## Evaluator Base Class

::: envgen.evaluators.base.Evaluator
    options:
      show_source: true
      show_root_heading: true

## SkillEvaluator

`SkillEvaluator` is the historical class name. It reports five normalized task-outcome metrics: movement success rate, objective progress, collection success rate, collection completion fraction, and estimated path efficiency. These metrics describe observed episodes; they are not validated measures of cognitive skills. The overall score is an uncalibrated average of the metrics.

::: envgen.evaluators.skill_evaluator.SkillEvaluator
    options:
      show_source: true
