import os
import warnings

import dash
from dash import dcc, html
from dash.dependencies import Input, Output
import dash_bootstrap_components as dbc
from dash import dash_table

import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder, LabelEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    confusion_matrix,
    classification_report,
    accuracy_score,
)
import xgboost as xgb

# ============================================================
# 1. CARGA DE DATOS (SOLO PKL)
# ============================================================

warnings.filterwarnings("ignore")

DATA_PATH = os.path.join("data", "data_limpia.pkl")
if not os.path.exists(DATA_PATH):
    raise FileNotFoundError(f"No se encontró {DATA_PATH}. Coloca ahí data_limpia.pkl.")

df = pd.read_pickle(DATA_PATH).copy()

# ============================================================
# 2. CONFIG GENERALES
# ============================================================

target_col = "credit_score"
if target_col not in df.columns:
    raise ValueError(f"No se encontró la columna objetivo '{target_col}' en el PKL.")

df[target_col] = df[target_col].astype(str)

# Columnas para EDA (basadas en tu app.py anterior)
num_cols_all = [
    "age", "annual_income", "monthly_inhand_salary", "num_bank_accounts",
    "num_credit_card", "interest_rate", "delay_from_due_date",
    "num_of_delayed_payment", "changed_credit_limit", "num_credit_inquiries",
    "outstanding_debt", "credit_utilization_ratio", "credit_history_age",
    "total_emi_per_month", "amount_invested_monthly", "monthly_balance"
]

cat_cols_all = [
    "occupation", "credit_mix", "payment_of_min_amount", "payment_behaviour",
    "not_specified", "credit_builder_loan", "personal_loan",
    "debt_consolidation_loan", "student_loan", "payday_loan", "mortgage_loan",
    "auto_loan", "home_equity_loan"
]

def _has_numeric_values(frame: pd.DataFrame, c: str) -> bool:
    if c not in frame.columns:
        return False
    s = pd.to_numeric(frame[c], errors="coerce").replace([np.inf, -np.inf], np.nan)
    return s.notna().sum() > 0

num_cols = [c for c in num_cols_all if c in df.columns and _has_numeric_values(df, c)]
cat_cols = [c for c in cat_cols_all if c in df.columns]

# ============================================================
# 3. CONFIG PARA EL MODELO XGBOOST (ENTRENADO EN VIVO)
# ============================================================

# columnas que usó el modelo optimizado (sin annual_income)
numerical_cols_model = [
    "age",
    "monthly_inhand_salary",
    "num_bank_accounts",
    "num_credit_card",
    "interest_rate",
    "delay_from_due_date",
    "num_of_delayed_payment",
    "changed_credit_limit",
    "num_credit_inquiries",
    "outstanding_debt",
    "credit_utilization_ratio",
    "credit_history_age",
    "total_emi_per_month",
    "amount_invested_monthly",
    "monthly_balance",
]

categorical_cols_model = [
    "occupation",
    "credit_mix",
    "payment_of_min_amount",
    "payment_behaviour",
]

loan_cols = [
    "not_specified",
    "credit_builder_loan",
    "personal_loan",
    "debt_consolidation_loan",
    "student_loan",
    "payday_loan",
    "mortgage_loan",
    "auto_loan",
    "home_equity_loan",
]

X = df.drop(columns=[target_col])
y = df[target_col]

# 3.1 Encoding del target y split
le = LabelEncoder()
y_enc = le.fit_transform(y)

X_train, X_test, y_train_enc, y_test_enc = train_test_split(
    X, y_enc, test_size=0.3, random_state=42, stratify=y_enc
)

# 3.2 Preprocesador (igual que en el training original)
preprocessor = ColumnTransformer(
    transformers=[
        ("num", StandardScaler(), numerical_cols_model),
        ("cat", OneHotEncoder(drop="first", sparse_output=False), categorical_cols_model),
    ],
    remainder="passthrough",  # aquí pasan los loan_cols
)

# Ajustamos solo para obtener nombres de features
preprocessor.fit(X_train)

ohe = preprocessor.named_transformers_["cat"]
ohe_feature_names = list(ohe.get_feature_names_out(categorical_cols_model))

feature_names = numerical_cols_model + ohe_feature_names + loan_cols

# 3.3 XGBoost con los hiperparámetros del Random Search (los que tú mostraste)
xgb_clf = xgb.XGBClassifier(
    colsample_bytree=0.9933692563579372,
    learning_rate=0.12964733273336593,
    max_depth=9,
    min_child_weight=1,
    n_estimators=173,
    reg_alpha=0.5081987767407187,
    reg_lambda=2.3916256135817635,
    subsample=0.943343521925488,
    random_state=42,
    n_jobs=-1,
    tree_method="hist",
    eval_metric="mlogloss",
)

best_model = Pipeline(
    steps=[
        ("preprocessor", preprocessor),
        ("xgb", xgb_clf),
    ]
)

# ENTRENAMOS EL MODELO AQUÍ (sin joblib, sin PKL)
best_model.fit(X_train, y_train_enc)

# 3.4 Predicciones, métricas, matriz de confusión
y_pred_enc = best_model.predict(X_test)
y_proba = best_model.predict_proba(X_test)

class_labels = le.classes_

cm = confusion_matrix(y_test_enc, y_pred_enc)
accuracy = accuracy_score(y_test_enc, y_pred_enc)

report_dict = classification_report(
    y_test_enc,
    y_pred_enc,
    target_names=class_labels,
    output_dict=True,
)

metrics_rows = []
for label in class_labels:
    row = {
        "Clase": label,
        "Precision": report_dict[label]["precision"],
        "Recall": report_dict[label]["recall"],
        "F1": report_dict[label]["f1-score"],
        "Soporte": int(report_dict[label]["support"]),
    }
    metrics_rows.append(row)

metrics_rows.append(
    {
        "Clase": "macro avg",
        "Precision": report_dict["macro avg"]["precision"],
        "Recall": report_dict["macro avg"]["recall"],
        "F1": report_dict["macro avg"]["f1-score"],
        "Soporte": int(report_dict["macro avg"]["support"]),
    }
)
metrics_rows.append(
    {
        "Clase": "weighted avg",
        "Precision": report_dict["weighted avg"]["precision"],
        "Recall": report_dict["weighted avg"]["recall"],
        "F1": report_dict["weighted avg"]["f1-score"],
        "Soporte": int(report_dict["weighted avg"]["support"]),
    }
)

df_metrics = pd.DataFrame(metrics_rows)

# 3.5 Importancia de variables (Top 20)
xgb_model = best_model.named_steps["xgb"]
importances = xgb_model.feature_importances_

fi_df = (
    pd.DataFrame({"feature": feature_names, "importance": importances})
    .sort_values("importance", ascending=False)
    .head(20)
)

# ============================================================
# 4. AYUDAS GRÁFICAS PARA EDA (CÓDIGO REUTILIZADO DE app.py)
# ============================================================

def _empty_fig(msg="Sin datos con los filtros actuales"):
    fig = go.Figure()
    fig.add_annotation(text=msg, showarrow=False, font=dict(size=13))
    fig.update_xaxes(visible=False)
    fig.update_yaxes(visible=False)
    fig.update_layout(margin=dict(l=10, r=10, t=30, b=10))
    return fig

def _sanitize_numeric(df_in: pd.DataFrame, column: str):
    if column not in df_in.columns:
        return df_in.iloc[0:0]
    d = df_in[[column, target_col]].copy()
    d[column] = pd.to_numeric(d[column], errors="coerce").replace([np.inf, -np.inf], np.nan)
    d = d.dropna(subset=[column, target_col])
    return d

def numeric_histogram(data, column):
    d = _sanitize_numeric(data, column)
    if d.empty:
        return _empty_fig()
    fig = px.histogram(d, x=column, color=target_col, barmode="overlay", nbins=40)
    fig.update_layout(margin=dict(l=10, r=10, t=30, b=10))
    return fig

def numeric_box(data, column):
    d = _sanitize_numeric(data, column)
    if d.empty:
        return _empty_fig()
    fig = px.box(d, y=column, color=target_col, points="outliers")
    fig.update_layout(margin=dict(l=10, r=10, t=30, b=10))
    return fig

def categorical_bars(data, column):
    if column not in data.columns:
        return _empty_fig("Columna no encontrada")
    vc = data.groupby([column, target_col], dropna=False).size().reset_index(name="n")
    if vc.empty:
        return _empty_fig()
    fig = px.bar(vc, y=column, x="n", color=target_col, orientation="h", barmode="stack")
    fig.update_layout(margin=dict(l=10, r=10, t=30, b=10))
    return fig

def corr_heatmap(data, columns):
    cols = [c for c in (columns or []) if c in data.columns]
    if len(cols) < 2:
        return _empty_fig("Selecciona ≥ 2 variables")
    d = data[cols].apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan)
    if d.dropna(how="all").empty:
        return _empty_fig()
    corr = d.corr(numeric_only=True)
    if corr.isnull().all().all():
        return _empty_fig()
    fig = px.imshow(
        corr,
        text_auto=".2f",
        aspect="auto",
        color_continuous_scale="RdBu",
        zmin=-1,
        zmax=1,
    )
    fig.update_layout(margin=dict(l=10, r=10, t=30, b=10))
    return fig

def apply_base_filters(data, clase_sel, age_range, income_range):
    dfv = data.copy()
    if clase_sel:
        dfv = dfv[dfv[target_col].isin(clase_sel)]
    if "age" in dfv.columns and age_range:
        a = pd.to_numeric(dfv["age"], errors="coerce")
        dfv = dfv[(a >= age_range[0]) & (a <= age_range[1])]
    if "annual_income" in dfv.columns and income_range:
        inc = pd.to_numeric(dfv["annual_income"], errors="coerce")
        dfv = dfv[(inc >= income_range[0]) & (inc <= income_range[1])]
    return dfv

def cards_overview(data: pd.DataFrame):
    total = len(data)

    vc = (
        data[target_col]
        .astype(str)
        .value_counts(normalize=True, dropna=False)
        .sort_index()
    )
    df_bars = pd.DataFrame({target_col: vc.index.astype(str), "pct": vc.values})
    bars = px.bar(df_bars, x=target_col, y="pct", text="pct")
    bars.update_layout(margin=dict(l=10, r=10, t=30, b=10), yaxis_tickformat=".0%")

    estructura = pd.DataFrame({
        "columna": data.columns,
        "tipo": [str(data[c].dtype) for c in data.columns],
    })
    tabla = html.Table(
        [
            html.Thead(html.Tr([html.Th("columna"), html.Th("tipo")])),
            html.Tbody(
                [
                    html.Tr([html.Td(row["columna"]), html.Td(row["tipo"])])
                    for _, row in estructura.head(200).iterrows()
                ]
            ),
        ],
        style={"width": "100%", "display": "block", "overflowX": "auto"},
    )

    return html.Div(
        [
            html.Div(
                [
                    html.H3("Total registros"),
                    html.H1(f"{total:,}"),
                ],
                style={
                    "background": "#1113",
                    "padding": "12px",
                    "borderRadius": "12px",
                    "marginBottom": "10px",
                },
            ),
            html.Div(
                [
                    html.H3("Distribución por credit_score"),
                    dcc.Graph(figure=bars),
                ],
                style={
                    "background": "#1113",
                    "padding": "12px",
                    "borderRadius": "12px",
                    "marginBottom": "10px",
                },
            ),
            html.Div(
                [
                    html.H3("Estructura del dataset"),
                    tabla,
                ],
                style={
                    "background": "#1113",
                    "padding": "12px",
                    "borderRadius": "12px",
                    "marginBottom": "10px",
                },
            ),
        ]
    )

# Figuras iniciales para que todo se vea al cargar
_default_num = num_cols[0] if num_cols else None
_default_cat = cat_cols[0] if cat_cols else None
_initial_num_hist = numeric_histogram(df, _default_num) if _default_num else _empty_fig("Sin variables numéricas")
_initial_num_box = numeric_box(df, _default_num) if _default_num else _empty_fig("Sin variables numéricas")
_initial_cat_bar = categorical_bars(df, _default_cat) if _default_cat else _empty_fig("Sin variables categóricas")
_initial_corr = corr_heatmap(df, num_cols[:10]) if len(num_cols) >= 2 else _empty_fig("Selecciona ≥ 2 variables")

# ============================================================
# 5. FIGURAS DEL MODELO (MATRIZ + IMPORTANCIA)
# ============================================================

def make_confusion_heatmap():
    cm_df = pd.DataFrame(cm, index=class_labels, columns=class_labels)
    fig = px.imshow(
        cm_df,
        text_auto=True,
        color_continuous_scale="Blues",
        labels={"x": "Predicho", "y": "Real", "color": "Recuentos"},
        title="Matriz de Confusión (conjunto de prueba)",
    )
    fig.update_layout(height=450, margin=dict(l=40, r=20, t=60, b=40))
    return fig

def make_feature_importance_fig():
    fig = px.bar(
        fi_df.sort_values("importance", ascending=True),
        x="importance",
        y="feature",
        orientation="h",
        title="Importancia de Variables (Top 20) - XGBoost",
    )
    fig.update_layout(height=500, margin=dict(l=120, r=40, t=60, b=40))
    return fig

fig_confusion = make_confusion_heatmap()
fig_feature_importance = make_feature_importance_fig()

# ============================================================
# 6. APP DASH
# ============================================================

app = dash.Dash(
    __name__,
    external_stylesheets=[dbc.themes.BOOTSTRAP],
    suppress_callback_exceptions=True,
)
app.title = "Dashboard del Proyecto Final"
server = app.server

# ============================================================
# 7. SUB-TABS METODOLOGÍA
# ============================================================

subtabs_metodologia = dcc.Tabs(
    [
        dcc.Tab(
            label="a. Definición del Problema",
            children=[
                html.H4("a. Definición del Problema a Resolver"),
                html.Ul(
                    [
                        html.Li(
                            "Tipo de problema: clasificación multiclase "
                            "(Good / Standard / Poor)."
                        ),
                        html.Li("Variable objetivo: credit_score."),
                    ]
                ),
            ],
        ),
        dcc.Tab(
            label="b. Preparación de Datos",
            children=[
                html.H4("b. Preparación de los Datos"),
                html.Ul(
                    [
                        html.Li("Limpieza y transformación del dataset original."),
                        html.Li(
                            "División en entrenamiento (70%) y prueba (30%) "
                            "con muestreo estratificado."
                        ),
                    ]
                ),
            ],
        ),
        dcc.Tab(
            label="c. Selección del Modelo",
            children=[
                html.H4("c. Selección del Modelo o Algoritmo"),
                html.Ul(
                    [
                        html.Li(
                            "Se probaron varios modelos: KNN, Random Forest, XGBoost, etc."
                        ),
                        html.Li(
                            "El modelo seleccionado fue XGBoost optimizado con RandomizedSearchCV."
                        ),
                    ]
                ),
            ],
        ),
        dcc.Tab(
            label="d. Evaluación del Modelo",
            children=[
                html.H4("d. Entrenamiento y Evaluación del Modelo"),
                html.Ul(
                    [
                        html.Li(
                            "Métricas principales: Accuracy, Precision, Recall y F1 por clase."
                        ),
                        html.Li(
                            "Validación cruzada estratificada durante el tuning de hiperparámetros."
                        ),
                    ]
                ),
            ],
        ),
    ]
)

# ============================================================
# 8. SUB-TABS RESULTADOS (EDA + MODELO)
# ============================================================

# 8.1 EDA: usamos EXACTAMENTE los filtros de app.py
eda_layout = html.Div(
    [
        html.H4("a. Análisis Exploratorio de Datos (EDA)"),

        # --------- FILTROS GLOBALES (LOS MISMOS QUE ANTES) ----------
        html.Div(
            [
                html.Div(
                    [
                        html.Label("Filtrar por credit_score"),
                        dcc.Dropdown(
                            id="f_clase",
                            options=[
                                {"label": c, "value": c}
                                for c in sorted(df[target_col].unique())
                            ],
                            value=[],
                            multi=True,
                            placeholder="(Opcional)",
                        ),
                    ],
                    style={"marginBottom": "10px"},
                ),
                html.Div(
                    [
                        html.Label("Rango de edad"),
                        dcc.RangeSlider(
                            id="f_age",
                            min=float(
                                pd.to_numeric(df["age"], errors="coerce").min()
                            )
                            if "age" in df.columns
                            else 0.0,
                            max=float(
                                pd.to_numeric(df["age"], errors="coerce").max()
                            )
                            if "age" in df.columns
                            else 1.0,
                            value=[
                                float(
                                    pd.to_numeric(df["age"], errors="coerce").min()
                                )
                                if "age" in df.columns
                                else 0.0,
                                float(
                                    pd.to_numeric(df["age"], errors="coerce").max()
                                )
                                if "age" in df.columns
                                else 1.0,
                            ],
                            tooltip={"placement": "bottom"},
                            allowCross=False,
                        ),
                    ],
                    style={"marginBottom": "10px"},
                ),
                html.Div(
                    [
                        html.Label("Rango de ingresos anuales"),
                        dcc.RangeSlider(
                            id="f_income",
                            min=float(
                                pd.to_numeric(
                                    df.get("annual_income", pd.Series([0])),
                                    errors="coerce",
                                ).min()
                            ),
                            max=float(
                                pd.to_numeric(
                                    df.get("annual_income", pd.Series([1])),
                                    errors="coerce",
                                ).max()
                            ),
                            value=[
                                float(
                                    pd.to_numeric(
                                        df.get("annual_income", pd.Series([0])),
                                        errors="coerce",
                                    ).min()
                                ),
                                float(
                                    pd.to_numeric(
                                        df.get("annual_income", pd.Series([1])),
                                        errors="coerce",
                                    ).max()
                                ),
                            ],
                            tooltip={"placement": "bottom"},
                            allowCross=False,
                        ),
                    ],
                    style={"marginBottom": "10px"},
                ),
            ],
            style={"display": "grid", "gridTemplateColumns": "repeat(auto-fit, minmax(280px, 1fr))", "gap": "12px"},
        ),

        html.Hr(),

        # ---------- SUB-TABS DEL EDA (Overview, Numéricas, Categóricas, Correlaciones) ----------
        dcc.Tabs(
            [
                dcc.Tab(
                    label="Overview",
                    children=[html.Div(id="overview_cards", children=cards_overview(df))],
                ),
                dcc.Tab(
                    label="Numéricas",
                    children=[
                        html.Div(
                            [
                                html.Div(
                                    [
                                        html.Label("Variable numérica"),
                                        dcc.Dropdown(
                                            id="num_var",
                                            options=[
                                                {"label": c, "value": c}
                                                for c in num_cols
                                            ],
                                            value=_default_num,
                                        ),
                                    ],
                                    style={"marginBottom": "10px"},
                                ),
                                dcc.Graph(id="num_hist", figure=_initial_num_hist),
                                dcc.Graph(id="num_box", figure=_initial_num_box),
                            ]
                        )
                    ],
                ),
                dcc.Tab(
                    label="Categóricas",
                    children=[
                        html.Div(
                            [
                                html.Label("Variable categórica"),
                                dcc.Dropdown(
                                    id="cat_var",
                                    options=[
                                        {"label": c, "value": c}
                                        for c in cat_cols
                                    ],
                                    value=_default_cat,
                                ),
                                dcc.Graph(id="cat_bar", figure=_initial_cat_bar),
                            ]
                        )
                    ],
                ),
                dcc.Tab(
                    label="Correlaciones",
                    children=[
                        html.Div(
                            [
                                html.Label("Variables (numéricas)"),
                                dcc.Dropdown(
                                    id="corr_vars",
                                    options=[
                                        {"label": c, "value": c}
                                        for c in num_cols
                                    ],
                                    value=num_cols[:10],
                                    multi=True,
                                ),
                                dcc.Graph(id="corr_heat", figure=_initial_corr),
                            ]
                        )
                    ],
                ),
            ]
        ),
    ]
)

subtabs_resultados = dcc.Tabs(
    [
        dcc.Tab(label="a. EDA", children=[eda_layout]),

        dcc.Tab(
            label="b. Visualización del Modelo",
            children=[
                html.H4("b. Visualización del Modelo XGBoost"),
                html.P(
                    "Se muestran la matriz de confusión sobre el conjunto de prueba "
                    "y la importancia de variables del modelo XGBoost optimizado."
                ),
                dbc.Row(
                    [
                        dbc.Col(
                            dcc.Graph(
                                id="grafico-matriz-confusion",
                                figure=fig_confusion,
                            ),
                            md=6,
                        ),
                        dbc.Col(
                            dcc.Graph(
                                id="grafico-importancia",
                                figure=fig_feature_importance,
                            ),
                            md=6,
                        ),
                    ]
                ),
            ],
        ),

        dcc.Tab(
            label="c. Indicadores del Modelo",
            children=[
                html.H4("c. Indicadores de Evaluación del Modelo"),
                html.P(
                    f"Accuracy global del modelo XGBoost en el conjunto de prueba: "
                    f"{accuracy:.4f} ({accuracy*100:.2f}%)."
                ),
                html.H5("Métricas por clase y promedios"),
                dash_table.DataTable(
                    id="tabla-metricas",
                    columns=[
                        {"name": col, "id": col} for col in df_metrics.columns
                    ],
                    data=df_metrics.round(4).to_dict("records"),
                    style_table={
                        "overflowX": "auto",
                        "maxHeight": "400px",
                        "overflowY": "auto",
                    },
                ),
            ],
        ),
    ]
)

# ============================================================
# 9. TABS PRINCIPALES
# ============================================================

tabs_principales = [
    dcc.Tab(
        label="1. Introducción",
        children=[
            html.H2("Introducción"),
            html.P(
                "Resumen general del contexto del problema de riesgo crediticio, "
                "la motivación del proyecto y los principales hallazgos."
            ),
            html.P(
                "El objetivo es clasificar clientes en Good, Standard y Poor "
                "a partir de características financieras y de comportamiento."
            ),
        ],
    ),
    dcc.Tab(
        label="2. Contexto",
        children=[
            html.H2("Contexto"),
            html.P(
                "Descripción del origen del dataset, variables relevantes y "
                "relación con la gestión de riesgo crediticio."
            ),
        ],
    ),
    dcc.Tab(
        label="3. Planteamiento del Problema",
        children=[
            html.H2("Planteamiento del Problema"),
            html.P(
                "Construir un modelo que prediga la categoría de puntaje crediticio "
                "de cada cliente con un buen desempeño en las tres clases."
            ),
        ],
    ),
    dcc.Tab(
        label="4. Objetivos y Justificación",
        children=[
            html.H2("Objetivos y Justificación"),
            html.H4("Objetivo General"),
            html.Ul(
                [
                    html.Li(
                        "Desarrollar y evaluar un modelo de ML que clasifique "
                        "el puntaje crediticio en Good, Standard y Poor."
                    )
                ]
            ),
            html.H4("Objetivos Específicos"),
            html.Ul(
                [
                    html.Li("Realizar un EDA detallado del dataset."),
                    html.Li(
                        "Comparar diferentes modelos de clasificación y seleccionar el mejor."
                    ),
                    html.Li(
                        "Interpretar los resultados del modelo seleccionado "
                        "en términos de variables más influyentes."
                    ),
                ]
            ),
            html.H4("Justificación"),
            html.P(
                "Un buen modelo de scoring apoya decisiones de otorgamiento de crédito "
                "y gestión del riesgo."
            ),
        ],
    ),
    dcc.Tab(
        label="5. Marco Teórico",
        children=[
            html.H2("Marco Teórico"),
            html.P(
                "Conceptos de scoring crediticio, clasificación multiclase y métricas "
                "de evaluación como Accuracy, Precision, Recall y F1."
            ),
        ],
    ),
    dcc.Tab(
        label="6. Metodología",
        children=[
            html.H2("Metodología"),
            subtabs_metodologia,
        ],
    ),
    dcc.Tab(
        label="7. Resultados y Análisis Final",
        children=[
            html.H2("Resultados y Análisis Final"),
            subtabs_resultados,
        ],
    ),
    dcc.Tab(
        label="8. Conclusiones",
        children=[
            html.H2("Conclusiones"),
            html.Ul(
                [
                    html.Li(
                        "El modelo XGBoost optimizado logra un desempeño robusto "
                        "y balanceado en las tres clases."
                    ),
                    html.Li(
                        "Variables como interés, deuda y comportamiento de pago "
                        "son claves para explicar el puntaje."
                    ),
                ]
            ),
        ],
    ),
]

# ============================================================
# 10. LAYOUT
# ============================================================

app.layout = dbc.Container(
    [
        html.H1("Dashboard del Proyecto Final", className="text-center my-4"),
        dcc.Tabs(tabs_principales),
    ],
    fluid=True,
)

# ============================================================
# 11. CALLBACKS DE EDA (LOS MISMOS QUE EN app.py)
# ============================================================

@app.callback(
    Output("overview_cards", "children"),
    Input("f_clase", "value"),
    Input("f_age", "value"),
    Input("f_income", "value"),
)
def update_overview(clase_sel, age_range, income_range):
    try:
        dfv = apply_base_filters(df, clase_sel, age_range, income_range)
        return cards_overview(dfv if not dfv.empty else df.head(0))
    except Exception as e:
        print("OVERVIEW ERROR:", e)
        return html.Div("No se pudo generar Overview.")

@app.callback(
    Output("num_hist", "figure"),
    Output("num_box", "figure"),
    Input("f_clase", "value"),
    Input("f_age", "value"),
    Input("f_income", "value"),
    Input("num_var", "value"),
)
def update_numeric(clase_sel, age_range, income_range, var):
    try:
        if not var or var not in df.columns:
            return _empty_fig(), _empty_fig()
        dfv = apply_base_filters(df, clase_sel, age_range, income_range)
        if dfv.empty:
            return _empty_fig(), _empty_fig()
        return numeric_histogram(dfv, var), numeric_box(dfv, var)
    except Exception as e:
        print("NUMERIC ERROR:", e)
        return _empty_fig(), _empty_fig()

@app.callback(
    Output("cat_bar", "figure"),
    Input("f_clase", "value"),
    Input("f_age", "value"),
    Input("f_income", "value"),
    Input("cat_var", "value"),
)
def update_categorical(clase_sel, age_range, income_range, var):
    try:
        if not var or var not in df.columns:
            return _empty_fig("Selecciona una variable")
        dfv = apply_base_filters(df, clase_sel, age_range, income_range)
        if dfv.empty:
            return _empty_fig()
        return categorical_bars(dfv, var)
    except Exception as e:
        print("CATEGORICAL ERROR:", e)
        return _empty_fig()

@app.callback(
    Output("corr_heat", "figure"),
    Input("f_clase", "value"),
    Input("f_age", "value"),
    Input("f_income", "value"),
    Input("corr_vars", "value"),
)
def update_corr(clase_sel, age_range, income_range, vars_sel):
    try:
        dfv = apply_base_filters(df, clase_sel, age_range, income_range)
        if dfv.empty:
            return _empty_fig()
        return corr_heatmap(dfv, vars_sel)
    except Exception as e:
        print("CORR ERROR:", e)
        return _empty_fig()

# ============================================================
# 12. RUN
# ============================================================

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 8050))
    app.run(debug=False, host="0.0.0.0", port=port)
