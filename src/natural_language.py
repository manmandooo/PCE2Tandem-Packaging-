from src.query_parser import describe_constraints, parse_design_query
from src.real_pipeline import recommend_structures, recommend_structures_from_jsc


def recommend_from_text(
    text,
    n_candidates=6000,
    top_k=10,
    model_name="HGB",
    language="ko",
):
    parsed = parse_design_query(text)
    common = {
        "n_candidates": n_candidates,
        "top_k": top_k,
        "model_name": model_name,
        "constraints": parsed["constraints"],
    }
    if parsed["target_type"] == "JSC":
        result = recommend_structures_from_jsc(
            target_jsc=parsed["target_value"],
            **common,
        )
    else:
        result = recommend_structures(
            target_pce=parsed["target_value"],
            objective=parsed["objective"],
            **common,
        )
    return parsed, result, build_answer(parsed, result, model_name, language)


def build_answer(parsed, result, model_name, language="ko"):
    target = parsed["target_value"]
    target_text = (
        f"total Jsc {target:g} mA/cm²"
        if parsed["target_type"] == "JSC"
        else f"PCE {target:g}%"
    )
    conditions = describe_constraints(parsed["constraints"], language=language)

    if language == "en":
        condition_text = ", ".join(conditions) if conditions else "no additional structural constraints"
        if result.empty:
            return (
                f"No candidate within the training distribution was found for "
                f"target {target_text} with the input conditions ({condition_text})."
            )
        best = result.iloc[0]
        details = [
            f"predicted PCE {best['PCE_pred']:.2f}%",
            f"predicted total Jsc {best['total_Jsc_pred']:.2f} mA/cm²",
        ]
        for constraint in parsed["constraints"]:
            column = constraint["column"]
            if column in best:
                details.append(f"{column} {best[column]:.3g}")
        return (
            f"After applying target {target_text} and the input conditions "
            f"({condition_text}), the candidates were re-evaluated with the "
            f"{model_name} model. The top recommended structure has "
            f"{', '.join(details)}."
        )

    condition_text = ", ".join(conditions) if conditions else "추가 구조 조건 없음"
    if result.empty:
        return (
            f"목표 {target_text}와 입력 조건({condition_text})을 만족하면서 "
            "학습 분포 안에 있는 후보를 찾지 못했습니다."
        )

    best = result.iloc[0]
    details = [
        f"예측 PCE {best['PCE_pred']:.2f}%",
        f"예측 total Jsc {best['total_Jsc_pred']:.2f} mA/cm²",
    ]
    for constraint in parsed["constraints"]:
        column = constraint["column"]
        if column in best:
            details.append(f"{column} {best[column]:.3g}")

    return (
        f"목표 {target_text}와 입력 조건({condition_text})을 적용한 뒤 "
        f"{model_name} 모델로 다시 예측했습니다. "
        f"첫 번째 추천 구조는 {', '.join(details)}입니다."
    )
