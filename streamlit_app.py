# -*- coding: utf-8 -*-
"""
Spectroscopic Discrimination of Structurally Similar Pharmaceutical Compounds
Streamlit application: UV-Visible and FTIR comparison
"""

import io
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st

st.set_page_config(
    page_title="Pharmaceutical Spectroscopy",
    page_icon="🧪",
    layout="wide"
)

COMPOUNDS = {
    "Duloxetine": {
        "arabic": "دولوكسيتين",
        "formula": "C18H19NOS",
        "mw": 297.42,
        "elements": "C, H, N, O, S",
        "groups": [
            "حلقة نفثالين عطرية (Naphthalene)",
            "حلقة ثايوفين تحتوي على الكبريت (Thiophene)",
            "مجموعة أمين ثانوي (Secondary amine)",
            "رابطة إيثر (Ether)"
        ],
        "notes": (
            "في المستحضر الظاهر pms-Duloxetine تكون المادة الفعالة عادةً "
            "Duloxetine hydrochloride. الصيغة والكتلة أعلاه تخصان قاعدة "
            "Duloxetine الحرة؛ أما ملح الهيدروكلوريد فصيغته C18H20ClNOS "
            "وكتلته المولية نحو 333.88 g/mol. يجب تحديد صورة المادة القياسية "
            "المستخدمة قبل تحضير المحاليل والحسابات."
        ),
        "ftir": [
            ("3100–3000", "امتدادات C–H العطرية"),
            ("2960–2800", "امتدادات C–H الأليفاتية"),
            ("1600–1450", "اهتزازات C=C في الحلقات العطرية"),
            ("1300–1000", "اهتزازات C–N و C–O بحسب البيئة الكيميائية"),
            ("850–700", "انحناءات C–H خارج المستوى في الحلقات العطرية")
        ]
    },
    "Imipramine": {
        "arabic": "إيميبرامين",
        "formula": "C19H24N2",
        "mw": 280.41,
        "elements": "C, H, N",
        "groups": [
            "نظام حلقات ثلاثية عطرية من نوع Dibenzazepine",
            "سلسلة جانبية أليفاتية",
            "مجموعة أمين ثالثي (Tertiary amine)"
        ],
        "notes": (
            "قد تكون المادة القياسية أو المستحضر على هيئة Imipramine "
            "hydrochloride؛ الصيغة والكتلة هنا تخصان القاعدة الحرة. "
            "ملح الهيدروكلوريد صيغته C19H25ClN2 وكتلته المولية نحو 316.87 g/mol."
        ),
        "ftir": [
            ("3100–3000", "امتدادات C–H العطرية"),
            ("2960–2800", "امتدادات C–H الأليفاتية"),
            ("1600–1450", "اهتزازات C=C في الحلقات العطرية"),
            ("1350–1000", "اهتزازات مرتبطة بـ C–N"),
            ("900–700", "انحناءات C–H العطرية خارج المستوى")
        ]
    },
    "Acetylsalicylic acid (Aspirin)": {
        "arabic": "حمض أسيتيل الساليسيليك (الأسبرين)",
        "formula": "C9H8O4",
        "mw": 180.16,
        "elements": "C, H, O",
        "groups": [
            "مجموعة حمض كربوكسيلي (Carboxylic acid)",
            "مجموعة إستر (Ester)",
            "حلقة بنزين عطرية"
        ],
        "notes": (
            "الأسبرين يحتوي على مجموعتي كربونيل مختلفتين كيميائياً: "
            "كربونيل الحمض الكربوكسيلي وكربونيل الإستر. قد تتأثر الأطياف "
            "بالتحلل المائي والرطوبة وظروف التحضير."
        ),
        "ftir": [
            ("3300–2500", "امتداد O–H عريض لحمض كربوكسيلي"),
            ("1760–1735", "امتداد C=O للإستر"),
            ("1715–1680", "امتداد C=O للحمض الكربوكسيلي"),
            ("1600–1450", "اهتزازات C=C عطرية"),
            ("1300–1000", "اهتزازات C–O")
        ]
    },
    "Paracetamol": {
        "arabic": "باراسيتامول",
        "formula": "C8H9NO2",
        "mw": 151.16,
        "elements": "C, H, N, O",
        "groups": [
            "مجموعة فينولية (Phenolic O–H)",
            "مجموعة أميد (Amide)",
            "حلقة بنزين عطرية"
        ],
        "notes": (
            "يحتوي الباراسيتامول على مجموعة هيدروكسيل فينولية ومجموعة "
            "أميد؛ وقد تظهر مساهمة الروابط الهيدروجينية في اتساع بعض الحزم."
        ),
        "ftir": [
            ("3600–3200", "امتداد O–H الفينولي و N–H الأميدي"),
            ("1680–1630", "امتداد C=O للأميد"),
            ("1610–1500", "اهتزازات الحلقة العطرية واهتزازات الأميد"),
            ("1320–1200", "اهتزازات C–N و C–O"),
            ("850–800", "انحناء C–H خارج المستوى")
        ]
    }
}
def read_spectrum(uploaded_file, x_kind):
    """Read CSV/TXT with two numeric columns; tolerate common separators."""
    raw = uploaded_file.getvalue()
    last_error = None
    df = None
    for sep in [",", ";", "\t", None]:
        try:
            df = pd.read_csv(io.BytesIO(raw), sep=sep, engine="python", comment="#")
            if df.shape[1] >= 2:
                break
        except Exception as exc:
            last_error = exc
            df = None
    if df is None or df.shape[1] < 2:
        raise ValueError(f"تعذر قراءة الملف. تأكد أنه CSV أو TXT بعمودين. {last_error}")

    numeric_cols = []
    for col in df.columns:
        vals = pd.to_numeric(
            df[col].astype(str).str.replace(",", ".", regex=False),
            errors="coerce"
        )
        if vals.notna().sum() >= 3:
            numeric_cols.append((col, vals))

    if len(numeric_cols) < 2:
        raise ValueError("لم أجد عمودين رقميين كافيين. احفظ الطيف بعمود X وعمود Y.")

    x_col, x_vals = numeric_cols[0]
    y_col, y_vals = numeric_cols[1]
    out = pd.DataFrame({"x": x_vals, "y": y_vals}).dropna()
    out = out.sort_values("x").drop_duplicates("x")
    if len(out) < 3:
        raise ValueError("يجب أن يحتوي الطيف على ثلاث نقاط مختلفة على الأقل.")
    return out, str(x_col), str(y_col)


def cosine_similarity(ref, sample):
    low = max(ref["x"].min(), sample["x"].min())
    high = min(ref["x"].max(), sample["x"].max())
    if low >= high:
        raise ValueError("لا يوجد تداخل بين المجالين الطيفيين.")
    grid = np.linspace(low, high, 1500)
    y1 = np.interp(grid, ref["x"], ref["y"])
    y2 = np.interp(grid, sample["x"], sample["y"])
    y1 = y1 - np.mean(y1)
    y2 = y2 - np.mean(y2)
    den = np.linalg.norm(y1) * np.linalg.norm(y2)
    if den == 0:
        return np.nan
    return float(np.dot(y1, y2) / den)


def plot_two_spectra(ref, sample, x_label, y_label, title, invert=False):
    fig, ax = plt.subplots(figsize=(10, 4.8))
    ax.plot(ref["x"], ref["y"], label="Standard", linewidth=1.5)
    ax.plot(sample["x"], sample["y"], label="Unknown X", linewidth=1.5)
    ax.set_xlabel(x_label)
    ax.set_ylabel(y_label)
    ax.set_title(title)
    ax.grid(True, alpha=0.25)
    ax.legend()
    if invert:
        ax.invert_xaxis()
    fig.tight_layout()
    return fig


def peak_table(data, n=10, largest=True):
    work = data.copy()
    work["signal_abs"] = work["y"].abs()
    result = work.nlargest(n, "signal_abs")[["x", "y"]]
    return result.reset_index(drop=True)


st.title("🧪 التمييز الطيفي للمركبات الدوائية المتشابهة بنيوياً")
st.markdown(
    "**Spectroscopic Discrimination of Structurally Similar Pharmaceutical Compounds**  \n"
    "تحليل ومقارنة UV–Visible وFTIR لمركبات Duloxetine وImipramine وAspirin وParacetamol"
)

st.warning(
    "تنبيه علمي: البرنامج أداة مساعدة لتحليل ملفات الأطياف والبيانات المختبرية، "
    "ولا يثبت هوية المادة أو نقاوتها بصورة منفردة. يجب تأكيد النتائج باستخدام "
    "مواد قياسية موثقة، وضوابط جودة، وظروف قياس متطابقة."
)

with st.sidebar:
    st.header("إعدادات الدراسة")
    selected_compound = st.selectbox(
        "اختر المادة القياسية للمقارنة مع X",
        list(COMPOUNDS.keys()),
        index=0
    )
    st.markdown("---")
    st.caption("العينة المجهولة X المحددة في مشروعك:")
    st.markdown("**pms-Duloxetine 30 mg**")
    st.caption("ارفع ملفات CSV/TXT المصدّرة من أجهزة المختبر.")

tab_info, tab_uv, tab_ftir, tab_cal, tab_method = st.tabs([
    "معلومات المركبات",
    "UV–Visible",
    "FTIR",
    "المعايرة والحسابات",
    "إرشادات المختبر"
])

with tab_info:
    st.header("التركيب الكيميائي للمركبات")
    for name, info in COMPOUNDS.items():
        with st.expander(f"{info['arabic']} — {name}", expanded=(name == selected_compound)):
            c1, c2, c3 = st.columns(3)
            c1.metric("الصيغة الجزيئية للقاعدة/المركب", info["formula"])
            c2.metric("الكتلة المولية (g/mol)", f"{info['mw']:.2f}")
            c3.metric("العناصر", info["elements"])
            st.markdown("**المجاميع أو الأجزاء التركيبية المهمة:**")
            for group in info["groups"]:
                st.write(f"- {group}")
            st.info(info["notes"])
            st.markdown("**مناطق FTIR الاسترشادية (cm⁻¹):**")
            st.table(pd.DataFrame(info["ftir"], columns=["المنطقة التقريبية", "التعيين المحتمل"]))
    st.caption(
        "مناطق FTIR تقريبية وليست قيماً تشخيصية مطلقة؛ تتغير باختلاف الحالة الصلبة، "
        "نوع الملح، المذيب، تقنية ATR/KBr، والترابط الهيدروجيني."
    )

with tab_uv:
    st.header("تحليل UV–Visible ومقارنة العينة X بالقياسي")
    st.write(
        "ارفع طيف القياسي للمركب المختار وطيف العينة المجهولة X. "
        "يجب أن يكون المحور الأفقي الطول الموجي بوحدة nm، والمحور العمودي الامتصاصية."
    )
    col1, col2 = st.columns(2)
    with col1:
        uv_standard_file = st.file_uploader("ملف UV للمادة القياسية (CSV/TXT)", type=["csv", "txt"], key="uv_std")
    with col2:
        uv_unknown_file = st.file_uploader("ملف UV للعينة X (CSV/TXT)", type=["csv", "txt"], key="uv_unknown")

    st.caption("يفضل أن يحتوي الملف على عمودين رقميين: Wavelength (nm) وAbsorbance.")
    if uv_standard_file and uv_unknown_file:
        try:
            uv_std, _, _ = read_spectrum(uv_standard_file, "wavelength")
            uv_x, _, _ = read_spectrum(uv_unknown_file, "wavelength")
            fig = plot_two_spectra(
                uv_std, uv_x, "Wavelength (nm)", "Absorbance (A)",
                f"UV-Visible: {selected_compound} vs Unknown X"
            )
            st.pyplot(fig)
            std_max = uv_std.loc[uv_std["y"].idxmax()]
            x_max = uv_x.loc[uv_x["y"].idxmax()]
            sim = cosine_similarity(uv_std, uv_x)
            m1, m2, m3 = st.columns(3)
            m1.metric("λmax للقياسي", f"{std_max['x']:.2f} nm")
            m2.metric("λmax للعينة X", f"{x_max['x']:.2f} nm")
            m3.metric("تشابه شكل الطيف", "غير متاح" if np.isnan(sim) else f"{sim*100:.2f}%")
            st.markdown("**أعلى قمم الامتصاص المسجلة:**")
            st.write("القياسي")
            st.dataframe(peak_table(uv_std), use_container_width=True)
            st.write("العينة X")
            st.dataframe(peak_table(uv_x), use_container_width=True)
            st.caption(
                "قيمة λmax تعتمد على المذيب ودرجة الحموضة والتركيز وطبيعة الجهاز. "
                "لا تعتمد قيمة نظرية واحدة دون قياس فعلي. نسبة التشابه مقياس رياضي "
                "لشكل المنحنى وليست احتمالاً إحصائياً لصحة الهوية."
            )
        except Exception as exc:
            st.error(f"تعذر تحليل ملفات UV: {exc}")
    else:
        st.info("ارفع الملفين حتى تظهر المقارنة والقمم.")

with tab_ftir:
    st.header("تحليل FTIR ومقارنة البصمة الطيفية")
    st.write(
        "ارفع طيف FTIR للقياسي وطيف العينة X. المحور الأفقي هو العدد الموجي cm⁻¹. "
        "يجب أن تكون الإشارتان من النوع نفسه: Absorbance مع Absorbance أو "
        "%Transmittance مع %Transmittance."
    )
    col1, col2 = st.columns(2)
    with col1:
        ftir_standard_file = st.file_uploader("ملف FTIR للمادة القياسية", type=["csv", "txt"], key="ftir_std")
    with col2:
        ftir_unknown_file = st.file_uploader("ملف FTIR للعينة X", type=["csv", "txt"], key="ftir_unknown")

    signal_type = st.selectbox("نوع إشارة المحور العمودي", ["Absorbance", "% Transmittance"])
    if ftir_standard_file and ftir_unknown_file:
        try:
            ft_std, _, _ = read_spectrum(ftir_standard_file, "wavenumber")
            ft_x, _, _ = read_spectrum(ftir_unknown_file, "wavenumber")
            fig = plot_two_spectra(
                ft_std, ft_x, "Wavenumber (cm-1)", signal_type,
                f"FTIR: {selected_compound} vs Unknown X",
                invert=True
            )
            st.pyplot(fig)
            sim = cosine_similarity(ft_std, ft_x)
            st.metric("تشابه الطيفين (Cosine similarity)", "غير متاح" if np.isnan(sim) else f"{sim*100:.2f}%")
            st.markdown("**أبرز 10 نقاط/قمم في طيف العينة X:**")
            st.dataframe(peak_table(ft_x, 10), use_container_width=True)
            st.caption(
                "هذه النقاط ليست تعييناً آلياً للمجاميع الوظيفية. يجب قراءة مواضع الحزم "
                "وشكلها وشدتها ومقارنتها بالمراجع والطيف القياسي. إذا كانت البيانات "
                "%Transmittance فقد تمثل القمم انخفاضات في الإشارة؛ راجع طريقة تصدير الجهاز."
            )
        except Exception as exc:
            st.error(f"تعذر تحليل ملفات FTIR: {exc}")
    else:
        st.info("ارفع ملفي FTIR حتى تظهر المقارنة.")

with tab_cal:
    st.header("منحنى المعايرة وحساب تركيز العينة المجهولة X")
    st.markdown(
        "أدخل تراكيز المحاليل القياسية وامتصاصيتها المقاسة عند λmax بعد تصفير الجهاز "
        "باستخدام Blank مناسب. استخدم الوحدات نفسها في جميع الحسابات."
    )
    default_df = pd.DataFrame({
        "Concentration_mg_L": [2.0, 4.0, 6.0, 8.0, 10.0],
        "Absorbance": [0.10, 0.20, 0.30, 0.40, 0.50]
    })
    st.caption("القيم الافتراضية توضيحية فقط؛ استبدلها بقراءاتك المختبرية الحقيقية.")
    cal_df = st.data_editor(default_df, num_rows="dynamic", use_container_width=True)
    unknown_abs = st.number_input("امتصاصية العينة X عند λmax", min_value=0.0, value=0.25, step=0.01)
    dilution_factor = st.number_input("عامل التخفيف الكلي (DF)", min_value=0.000001, value=1.0, step=1.0)
    final_volume_ml = st.number_input("الحجم النهائي للمستخلص (mL) — اختياري", min_value=0.0, value=0.0, step=1.0)
    nominal_amount_mg = st.number_input("الكمية الاسمية المراد المقارنة بها (mg) — اختياري", min_value=0.0, value=30.0, step=1.0)

    clean = cal_df.dropna()
    if len(clean) >= 2 and clean["Concentration_mg_L"].nunique() >= 2:
        conc = clean["Concentration_mg_L"].astype(float).to_numpy()
        absorb = clean["Absorbance"].astype(float).to_numpy()
        slope, intercept = np.polyfit(conc, absorb, 1)
        predicted = slope * conc + intercept
        ss_res = np.sum((absorb - predicted) ** 2)
        ss_tot = np.sum((absorb - np.mean(absorb)) ** 2)
        r_squared = 1 - ss_res / ss_tot if ss_tot > 0 else np.nan

        fig, ax = plt.subplots(figsize=(8, 4.5))
        ax.scatter(conc, absorb, label="Standard measurements")
        line_x = np.linspace(np.min(conc), np.max(conc), 100)
        ax.plot(line_x, slope * line_x + intercept, label="Linear regression")
        ax.set_xlabel("Concentration (mg/L)")
        ax.set_ylabel("Absorbance")
        ax.set_title("Calibration curve")
        ax.grid(True, alpha=0.25)
        ax.legend()
        fig.tight_layout()
        st.pyplot(fig)

        st.code(
            f"A = {slope:.6f} C + ({intercept:.6f})\n"
            f"R2 = {r_squared:.6f}\n"
            f"C = (A - intercept) / slope"
        )

        if slope != 0:
            concentration_in_measured_solution = (unknown_abs - intercept) / slope
            original_concentration = concentration_in_measured_solution * dilution_factor
            st.metric("تركيز العينة قبل التخفيف", f"{original_concentration:.4f} mg/L")

            if final_volume_ml > 0:
                mass_mg = original_concentration * final_volume_ml / 1000.0
                st.metric("الكتلة المحسوبة في المستخلص", f"{mass_mg:.4f} mg")
                if nominal_amount_mg > 0:
                    percent = (mass_mg / nominal_amount_mg) * 100
                    st.metric("النسبة مقارنة بالكمية الاسمية", f"{percent:.2f}%")
        else:
            st.error("ميل منحنى المعايرة يساوي صفراً؛ لا يمكن حساب التركيز.")
    else:
        st.info("أدخل نقطتين قياسيتين على الأقل بتركيزين مختلفين.")

    st.markdown("**المعادلات المستخدمة**")
    st.latex(r"A = \varepsilon b c")
    st.write("قانون بير–لامبرت: A الامتصاصية، ε معامل الامتصاص المولي، b طول المسار الضوئي (cm)، c التركيز.")
    st.latex(r"A = mC + b")
    st.write("معادلة خط المعايرة: A الامتصاصية، m الميل، C التركيز، b الجزء المقطوع.")
    st.latex(r"C_{unknown} = \frac{A_{unknown}-b}{m}")
    st.latex(r"\text{Mass (mg)} = \frac{C\,(mg/L)\times V\,(mL)}{1000}")
    st.latex(r"\%\text{ of label claim} = \frac{\text{Measured amount}}{\text{Nominal amount}}\times100")

with tab_method:
    st.header("إرشادات مختبرية أساسية")
    st.subheader("UV–Visible")
    st.markdown("""
1. شغّل الجهاز واتركه حتى يستقر وفق تعليمات الشركة المصنّعة.
2. اختر المذيب المناسب الذي يذيب المادة ولا يتداخل امتصاصه مع منطقة القياس.
3. حضّر Blank يحتوي المذيب وجميع مكونات الوسط ما عدا المادة المراد قياسها.
4. استخدم كوفيت نظيفة ومتطابقة؛ الكوارتز مناسب عادةً لقياسات UV.
5. اشطف الكوفيت بقليل من المحلول، أزل الفقاعات وامسح الجوانب الشفافة.
6. ضع الـBlank بالاتجاه نفسه واضبط خط الأساس/الصفر حسب تعليمات الجهاز.
7. قِس القياسي والعينة ضمن المجال الخطي، وسجّل λmax والامتصاصية.
8. لا تستخدم امتصاصية خارج المجال الخطي؛ خفّف العينة وسجّل عامل التخفيف.
""")
    st.subheader("FTIR")
    st.markdown("""
1. تأكد من نظافة سطح ATR، ونفّذ Background وفق تعليمات الجهاز.
2. سجّل طيف الخلفية ثم طيف القياسي والعينة المجهولة بالطريقة نفسها.
3. عند استخدام ATR، حقق تلامساً جيداً بين العينة والبلورة دون إتلافها.
4. عند استخدام KBr، يجب أن يكون جافاً وتُحضّر العينة وفق بروتوكول المختبر.
5. استخدم مدى عدد موجي ودقة وعدد مسحات متماثلة للقياسي والعينة.
6. افحص مناطق المجموعات الوظيفية ومنطقة البصمة، ثم قارن مواضع الحزم وشكلها وشدتها.
7. سجّل طريقة القياس والمعالجة مثل baseline correction وnormalization إن استُخدمت.
""")
    st.subheader("ملاحظات خاصة بعينة pms-Duloxetine")
    st.markdown("""
- العبوة تحمل اسم **pms-Duloxetine 30 mg**؛ تعامل معها كعينة مستحضر دوائي مجهول X.
- لا تفترض أن كامل وزن محتوى الكبسولة هو Duloxetine؛ فالمستحضر يحتوي سواغات.
- دوّن كتلة محتوى الكبسولة، وطريقة الاستخلاص، والمذيب، والحجم النهائي، وكل تخفيف.
- تأكد هل المقارنة على أساس Duloxetine hydrochloride أم مكافئ Duloxetine base.
- لا تتناول العينة أو تستخدمها علاجياً ضمن العمل المختبري.
""")

st.divider()
st.caption(
    "إعداد تعليمي لمشروع التخرج. راجع البيانات الخام وسجلات الجهاز والمراجع الدوائية المعتمدة "
    "قبل إدراج أي نتيجة في التقرير النهائي."
)
