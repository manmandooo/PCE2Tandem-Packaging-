import re


FEATURE_ALIASES = {
    "HTL thickness": [
        "htl thickness",
        "htl layer thickness",
        "hole transport layer thickness",
        "hole transporting layer thickness",
        "hole transport layer",
        "hole transporting layer",
        "htl 두께",
        "htl",
        "정공수송층 두께",
        "정공 수송층 두께",
        "정공수송층",
    ],
    "ETL Thickness": [
        "etl thickness",
        "etl layer thickness",
        "electron transport layer thickness",
        "electron transporting layer thickness",
        "electron transport layer",
        "electron transporting layer",
        "etl 두께",
        "etl",
        "전자수송층 두께",
        "전자 수송층 두께",
        "전자수송층",
    ],
    "perovskite Thickness": [
        "perovskite thickness",
        "perovskite layer thickness",
        "perov thickness",
        "perov layer thickness",
        "pvk thickness",
        "pvk layer thickness",
        "absorber thickness",
        "absorber layer thickness",
        "absorber",
        "perovskite",
        "perov",
        "pvk",
        "페로브스카이트층 두께",
        "페로브스카이트 두께",
        "페로브층 두께",
        "페로브 두께",
        "페로브스카이트층",
        "페로브스카이트",
        "페로브층",
        "페로브",
        "흡수층 두께",
        "흡수층",
    ],
    "silicon thickness": [
        "silicon thickness",
        "si thickness",
        "silicon wafer thickness",
        "si wafer thickness",
        "silicon",
        "si",
        "실리콘 두께",
        "실리콘",
    ],
    "perovskite band gap": [
        "perovskite band gap",
        "perovskite bandgap",
        "perov band gap",
        "perov bandgap",
        "perov bg",
        "pvk band gap",
        "pvk bandgap",
        "pvk bg",
        "band gap",
        "bandgap",
        "bg",
        "eg",
        "페로브스카이트 밴드갭",
        "페로브 밴드갭",
        "페로브 bg",
        "pvk 밴드갭",
        "pvk bg",
        "밴드갭",
    ],
    "Top pyramid height": [
        "top pyramid height",
        "front pyramid height",
        "upper pyramid height",
        "상부 피라미드 높이",
        "위 피라미드 높이",
    ],
    "Top pyramid angle": [
        "top pyramid angle",
        "front pyramid angle",
        "upper pyramid angle",
        "상부 피라미드 각도",
        "위 피라미드 각도",
    ],
    "Bottom pyramid height": [
        "bottom pyramid height",
        "rear pyramid height",
        "lower pyramid height",
        "하부 피라미드 높이",
        "아래 피라미드 높이",
    ],
    "Bottom pyramid angle": [
        "bottom pyramid angle",
        "rear pyramid angle",
        "lower pyramid angle",
        "하부 피라미드 각도",
        "아래 피라미드 각도",
    ],
    "Bottom silicon 1 Thickness": [
        "bottom silicon 1 thickness",
        "bottom si 1 thickness",
        "하부 실리콘 1 두께",
    ],
    "Bottom silicon 2 thickness": [
        "bottom silicon 2 thickness",
        "bottom si 2 thickness",
        "하부 실리콘 2 두께",
    ],
    "Cs": ["cs composition", "cs ratio", "cs content", "cs 조성", "cs 비율", "cs"],
    "FA": ["fa composition", "fa ratio", "fa content", "fa 조성", "fa 비율", "fa"],
    "MA": ["ma composition", "ma ratio", "ma content", "ma 조성", "ma 비율", "ma"],
    "I  ": ["iodine composition", "iodide ratio", "i ratio", "i 조성", "i 비율"],
    "Br": ["bromine composition", "bromide ratio", "br ratio", "br 조성", "br 비율"],
    "Cl ": ["chlorine composition", "chloride ratio", "cl ratio", "cl 조성", "cl 비율"],
}

DISPLAY_NAMES = {
    "HTL thickness": "HTL 두께",
    "ETL Thickness": "ETL 두께",
    "perovskite Thickness": "페로브스카이트 두께",
    "silicon thickness": "실리콘 두께",
    "perovskite band gap": "페로브스카이트 밴드갭",
    "Top pyramid height": "상부 피라미드 높이",
    "Top pyramid angle": "상부 피라미드 각도",
    "Bottom pyramid height": "하부 피라미드 높이",
    "Bottom pyramid angle": "하부 피라미드 각도",
    "Bottom silicon 1 Thickness": "하부 실리콘 1 두께",
    "Bottom silicon 2 thickness": "하부 실리콘 2 두께",
}

DISPLAY_NAMES_EN = {
    "HTL thickness": "HTL thickness",
    "ETL Thickness": "ETL thickness",
    "perovskite Thickness": "perovskite thickness",
    "silicon thickness": "silicon thickness",
    "perovskite band gap": "perovskite band gap",
    "Top pyramid height": "top pyramid height",
    "Top pyramid angle": "top pyramid angle",
    "Bottom pyramid height": "bottom pyramid height",
    "Bottom pyramid angle": "bottom pyramid angle",
    "Bottom silicon 1 Thickness": "bottom silicon 1 thickness",
    "Bottom silicon 2 thickness": "bottom silicon 2 thickness",
}


def _default_tolerance(column, value):
    if column == "perovskite band gap":
        return 0.05
    if column in {"Cs", "FA", "MA", "I  ", "Br", "Cl "}:
        return 0.05
    if "angle" in column.lower():
        return 3.0
    return max(5.0, abs(value) * 0.1)


def _detect_operator(context):
    if re.search(r"고정|정확히|fixed|fix|exactly", context):
        return "fixed"
    if re.search(r"이하|미만|최대|less than|below|under|maximum|max", context):
        return "max"
    if re.search(r"이상|초과|최소|greater than|above|over|minimum|min", context):
        return "min"
    if re.search(r"정도|쯤|근처|가까운|about|around|near|approximately", context):
        return "near"
    return "fixed"


def _find_target(normalized):
    pce_match = re.search(
        r"(?:target\s*|목표\s*)?(?:pce|efficiency|효율)"
        r"\s*(?:은|는|이|가|을|를|로|is|at|=|:)?\s*"
        r"([0-9]+(?:\.[0-9]+)?)\s*%?",
        normalized,
    )
    jsc_match = re.search(
        r"(?:target\s*|목표\s*)?(?:(?:total\s*)?j\s*sc|current density|short circuit current|전류밀도|단락전류)"
        r"\s*(?:은|는|이|가|을|를|로|is|at|=|:)?\s*"
        r"([0-9]+(?:\.[0-9]+)?)",
        normalized,
    )

    if pce_match and jsc_match:
        if jsc_match.start() < pce_match.start():
            return "JSC", float(jsc_match.group(1))
        return "PCE", float(pce_match.group(1))
    if jsc_match:
        return "JSC", float(jsc_match.group(1))
    if pce_match:
        return "PCE", float(pce_match.group(1))
    raise ValueError("목표 PCE 또는 Jsc를 찾지 못했습니다. 예: 목표 Jsc 18")


def parse_design_query(text):
    normalized = " ".join(str(text).lower().split())
    target_type, target_value = _find_target(normalized)

    constraints = []
    connector = (
        r"(?:은|는|이|가|을|를|로|의|=|:|is|are|at|to|of|about|around|near|"
        r"thickness|layer|value|두께|층|값)?"
    )
    for column, aliases in FEATURE_ALIASES.items():
        for alias in sorted(aliases, key=len, reverse=True):
            pattern = (
                r"(?<![a-z0-9])"
                + re.escape(alias)
                + r"(?![a-z0-9])"
                + r"\s*"
                + connector
                + r"\s*"
                + r"([0-9]+(?:\.[0-9]+)?)\s*(?:nm|ev|도|%)?"
            )
            match = re.search(pattern, normalized)
            if not match:
                continue

            value = float(match.group(1))
            context = normalized[
                max(0, match.start() - 14) : min(len(normalized), match.end() + 20)
            ]
            constraints.append(
                {
                    "column": column,
                    "value": value,
                    "operator": _detect_operator(context),
                    "tolerance": _default_tolerance(column, value),
                }
            )
            break

    objective = (
        "max_jsc"
        if re.search(r"(j\s*sc|전류).*(높|최대|high|max)|높은\s*(j\s*sc|전류)", normalized)
        else "balanced"
    )
    result = {
        "target_type": target_type,
        "target_value": target_value,
        "constraints": constraints,
        "objective": objective,
        "original_text": text,
    }
    if target_type == "PCE":
        result["target_pce"] = target_value
    else:
        result["target_jsc"] = target_value
    return result


def describe_constraints(constraints, language="ko"):
    descriptions = []
    names = DISPLAY_NAMES_EN if language == "en" else DISPLAY_NAMES
    for item in constraints:
        name = names.get(item["column"], item["column"])
        value = item["value"]
        if language == "en":
            if item["operator"] == "fixed":
                descriptions.append(f"{name} fixed at {value:g}")
            elif item["operator"] == "max":
                descriptions.append(f"{name} <= {value:g}")
            elif item["operator"] == "min":
                descriptions.append(f"{name} >= {value:g}")
            else:
                descriptions.append(f"{name} near {value:g}")
        elif item["operator"] == "fixed":
            descriptions.append(f"{name}를 {value:g}로 고정")
        elif item["operator"] == "max":
            descriptions.append(f"{name} {value:g} 이하")
        elif item["operator"] == "min":
            descriptions.append(f"{name} {value:g} 이상")
        else:
            descriptions.append(f"{name} {value:g} 근처")
    return descriptions
