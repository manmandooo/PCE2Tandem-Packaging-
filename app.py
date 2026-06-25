import streamlit as st

from src.natural_language import recommend_from_text
from src.real_pipeline import recommend_structures, recommend_structures_from_jsc
from src.training_data import (
    append_and_retrain,
    current_training_rows,
    read_uploaded_data,
    validate_uploaded_data,
)
from src.visualization import plot_jsc_distribution, plot_pce_distribution


TEXT = {
    "ko": {
        "language_label": "언어 / Language",
        "title": "탠덤 태양전지 구조 추천",
        "intro": "목표 PCE 또는 목표 total Jsc와 원하는 구조 조건을 입력하면, 후보 구조를 생성하고 선택한 forward 모델로 성능을 다시 예측합니다.",
        "settings": "설정",
        "n_candidates": "생성할 후보 수",
        "model": "예측 모델",
        "top_k": "추천 구조 수",
        "training_data": "학습 데이터 추가",
        "training_caption": "새 실험 데이터를 기존 데이터에 추가하고 HGB forward 모델을 다시 학습합니다. 생성 모델은 별도로 재학습해야 합니다.",
        "current_rows": "현재 학습 데이터: {rows:,}행",
        "training_file": "학습 데이터 파일",
        "training_help": "기존 Database.xlsx와 같은 열 구조를 사용하세요.",
        "upload_rows": "업로드 {uploaded:,}행 중 유효 {valid:,}행",
        "invalid_rows": "필수 값이 없는 {invalid:,}행은 제외됩니다.",
        "retrain": "데이터 추가 및 HGB 재학습",
        "retrain_spinner": "데이터를 백업하고 HGB를 다시 학습하고 있습니다...",
        "retrain_fail": "재학습에 실패했습니다: {error}",
        "duplicate": "모든 행이 기존 데이터와 중복되어 추가하지 않았습니다.",
        "retrain_success": "{added:,}행을 추가했습니다. 총 {total:,}행으로 HGB를 갱신했습니다.",
        "tab_text": "문장으로 추천받기",
        "tab_number": "숫자로 직접 입력",
        "text_label": "원하는 소자를 설명하세요",
        "text_example": "목표 Jsc 18 mA/cm²인 소자를 만들고 싶어. 페로브스카이트 두께는 700 nm로 고정해줘.",
        "text_button": "문장 조건으로 구조 추천",
        "text_spinner": "문장을 해석하고 후보 구조를 평가하고 있습니다...",
        "answer": "추천 답변",
        "parsed_caption": "해석한 목표 {target_type}: {target_value:g}{unit} | 인식한 구조 조건: {n_constraints}개 | 모델: {model}",
        "compare_info": "결과표의 `PCE/Jsc_compare_HGB`, `XGB`, `RF` 열은 동일한 구조를 세 모델이 각각 예측한 값입니다. `*_std_compare_*`가 클수록 fold 간 변동성이 큽니다.",
        "target_kind": "목표 종류",
        "target_pce": "목표 PCE (%)",
        "target_jsc": "목표 total Jsc (mA/cm²)",
        "manual_button": "숫자 조건으로 구조 추천",
        "manual_spinner": "후보 구조를 평가하고 있습니다...",
        "structures": "추천 구조",
        "manual_info": "결과표에서 동일 구조의 HGB/XGB/RF 예측값과 fold 표준편차를 함께 비교할 수 있습니다.",
        "empty_warning": "학습 분포와 허용 오차를 통과한 후보를 찾지 못했습니다. 후보 수를 늘리거나 구조 조건을 완화해 보세요.",
        "download": "결과 CSV 다운로드",
        "behaviors": {
            "HGB": "안정적이고 선택적인 예측. 기본 권장 모델입니다.",
            "XGB": "구조 변화와 데이터 노이즈에 민감하여 예측 변동이 큽니다.",
            "RF": "예측 범위가 좁고 극단값을 평균 쪽으로 당기는 보수적 모델입니다.",
        },
    },
    "en": {
        "language_label": "Language / 언어",
        "title": "Tandem Solar Cell Structure Recommender",
        "intro": "Enter a target PCE or total Jsc and optional structural constraints. The app generates candidate structures and re-evaluates them with the selected forward model.",
        "settings": "Settings",
        "n_candidates": "Number of generated candidates",
        "model": "Prediction model",
        "top_k": "Number of recommendations",
        "training_data": "Add training data",
        "training_caption": "Append new experimental data to the existing database and retrain the HGB forward model. The generative models must be retrained separately.",
        "current_rows": "Current training data: {rows:,} rows",
        "training_file": "Training data file",
        "training_help": "Use the same column structure as Database.xlsx.",
        "upload_rows": "Uploaded {uploaded:,} rows; {valid:,} valid rows",
        "invalid_rows": "{invalid:,} rows with missing required values will be excluded.",
        "retrain": "Add data and retrain HGB",
        "retrain_spinner": "Backing up data and retraining HGB...",
        "retrain_fail": "Retraining failed: {error}",
        "duplicate": "All rows are duplicates of the existing data. Nothing was added.",
        "retrain_success": "Added {added:,} rows. HGB was updated with {total:,} total rows.",
        "tab_text": "Recommend from text",
        "tab_number": "Direct numeric input",
        "text_label": "Describe the device you want",
        "text_example": "I want a device with target Jsc 18 mA/cm². Fix the perovskite thickness at 700 nm.",
        "text_button": "Recommend from text conditions",
        "text_spinner": "Parsing the sentence and evaluating candidate structures...",
        "answer": "Recommendation",
        "parsed_caption": "Parsed target {target_type}: {target_value:g}{unit} | Recognized structural constraints: {n_constraints} | Model: {model}",
        "compare_info": "The `PCE/Jsc_compare_HGB`, `XGB`, and `RF` columns show how each model predicts the same structure. Larger `*_std_compare_*` values indicate higher fold-to-fold variation.",
        "target_kind": "Target type",
        "target_pce": "Target PCE (%)",
        "target_jsc": "Target total Jsc (mA/cm²)",
        "manual_button": "Recommend from numeric conditions",
        "manual_spinner": "Evaluating candidate structures...",
        "structures": "Recommended structures",
        "manual_info": "The result table compares HGB/XGB/RF predictions and fold standard deviations for the same structures.",
        "empty_warning": "No candidate passed the training-distribution and tolerance filters. Try increasing the candidate count or relaxing structural constraints.",
        "download": "Download results as CSV",
        "behaviors": {
            "HGB": "Stable and selective prediction. Recommended as the default model.",
            "XGB": "Sensitive to structural changes and data noise, often showing larger prediction variation.",
            "RF": "Conservative model with a narrower prediction range, pulling extreme values toward the mean.",
        },
    },
}


st.set_page_config(
    page_title="Tandem Structure Recommender",
    layout="wide",
)


def show_results(result_df, target_type, target_value, model_name, file_suffix, labels):
    if result_df.empty:
        st.warning(labels["empty_warning"])
        return

    st.dataframe(result_df, use_container_width=True, hide_index=True)
    csv = result_df.to_csv(index=False).encode("utf-8-sig")
    target_label = "PCE" if target_type == "PCE" else "Jsc"
    st.download_button(
        label=labels["download"],
        data=csv,
        file_name=(
            f"recommended_{file_suffix}_{model_name}_"
            f"{target_label}{target_value:g}.csv"
        ),
        mime="text/csv",
    )

    col1, col2 = st.columns(2)
    with col1:
        target_pce = target_value if target_type == "PCE" else None
        st.pyplot(plot_pce_distribution(result_df, target_pce))
    with col2:
        target_jsc = target_value if target_type == "JSC" else None
        st.pyplot(plot_jsc_distribution(result_df, target_jsc))


with st.sidebar:
    language_name = st.radio(
        "Language / 언어",
        options=["한국어", "English"],
        horizontal=True,
    )
    language = "en" if language_name == "English" else "ko"
    labels = TEXT[language]

st.title(labels["title"])
st.write(labels["intro"])

with st.sidebar:
    st.header(labels["settings"])
    n_candidates = st.slider(
        labels["n_candidates"],
        min_value=100,
        max_value=60000,
        value=6000,
        step=100,
    )
    model_name = st.selectbox(labels["model"], options=["HGB", "XGB", "RF"])
    st.caption(labels["behaviors"][model_name])
    top_k = st.slider(
        labels["top_k"],
        min_value=1,
        max_value=50,
        value=10,
        step=1,
    )

    with st.expander(labels["training_data"]):
        st.caption(labels["training_caption"])
        st.write(labels["current_rows"].format(rows=current_training_rows()))
        training_file = st.file_uploader(
            labels["training_file"],
            type=["xlsx", "csv"],
            help=labels["training_help"],
        )
        upload_is_valid = False
        upload_bytes = None
        if training_file is not None:
            upload_bytes = training_file.getvalue()
            try:
                uploaded_df = read_uploaded_data(training_file.name, upload_bytes)
                _, upload_stats = validate_uploaded_data(uploaded_df)
                st.write(
                    labels["upload_rows"].format(
                        uploaded=upload_stats["uploaded_rows"],
                        valid=upload_stats["valid_rows"],
                    )
                )
                if upload_stats["invalid_rows"]:
                    st.warning(
                        labels["invalid_rows"].format(
                            invalid=upload_stats["invalid_rows"]
                        )
                    )
                upload_is_valid = True
            except Exception as exc:
                st.error(str(exc))

        retrain_button = st.button(
            labels["retrain"],
            disabled=not upload_is_valid,
        )
        if retrain_button and training_file is not None:
            with st.spinner(labels["retrain_spinner"]):
                try:
                    retrain_result = append_and_retrain(
                        training_file.name,
                        upload_bytes,
                    )
                except Exception as exc:
                    st.error(labels["retrain_fail"].format(error=exc))
                else:
                    if retrain_result["added_rows"] == 0:
                        st.info(labels["duplicate"])
                    else:
                        st.success(
                            labels["retrain_success"].format(
                                added=retrain_result["added_rows"],
                                total=retrain_result["total_rows"],
                            )
                        )


natural_tab, manual_tab = st.tabs([labels["tab_text"], labels["tab_number"]])

with natural_tab:
    design_request = st.text_area(
        labels["text_label"],
        value=labels["text_example"],
        height=110,
    )
    natural_button = st.button(
        labels["text_button"],
        type="primary",
    )

    if natural_button:
        with st.spinner(labels["text_spinner"]):
            try:
                parsed, natural_result, answer = recommend_from_text(
                    design_request,
                    n_candidates=n_candidates,
                    top_k=top_k,
                    model_name=model_name,
                    language=language,
                )
            except Exception as exc:
                st.error(str(exc))
            else:
                unit = "%" if parsed["target_type"] == "PCE" else " mA/cm²"
                st.subheader(labels["answer"])
                st.write(answer)
                st.caption(
                    labels["parsed_caption"].format(
                        target_type=parsed["target_type"],
                        target_value=parsed["target_value"],
                        unit=unit,
                        n_constraints=len(parsed["constraints"]),
                        model=model_name,
                    )
                )
                show_results(
                    natural_result,
                    parsed["target_type"],
                    parsed["target_value"],
                    model_name,
                    "natural_language",
                    labels,
                )
                st.info(labels["compare_info"])

with manual_tab:
    target_choice = st.radio(
        labels["target_kind"],
        options=["PCE (%)", "total Jsc (mA/cm²)"],
        horizontal=True,
    )
    if target_choice == "PCE (%)":
        target_type = "PCE"
        target_value = st.number_input(
            labels["target_pce"],
            min_value=0.0,
            max_value=50.0,
            value=35.0,
            step=0.1,
        )
    else:
        target_type = "JSC"
        target_value = st.number_input(
            labels["target_jsc"],
            min_value=0.0,
            max_value=50.0,
            value=18.0,
            step=0.1,
        )

    manual_button = st.button(labels["manual_button"])
    if manual_button:
        with st.spinner(labels["manual_spinner"]):
            if target_type == "JSC":
                result_df = recommend_structures_from_jsc(
                    target_jsc=target_value,
                    n_candidates=n_candidates,
                    top_k=top_k,
                    model_name=model_name,
                )
            else:
                result_df = recommend_structures(
                    target_pce=target_value,
                    n_candidates=n_candidates,
                    top_k=top_k,
                    model_name=model_name,
                )
        st.subheader(labels["structures"])
        st.caption(
            f"Model: {model_name} | Candidates: {n_candidates:,} | "
            f"Target: {target_type} {target_value:g}"
        )
        show_results(
            result_df,
            target_type,
            target_value,
            model_name,
            "manual",
            labels,
        )
        st.info(labels["manual_info"])
