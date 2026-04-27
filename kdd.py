import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report
)

ARQUIVO_ENTRADA = "adult-test.csv"
PASTA_SAIDA = "saida_kdd"
PASTA_GRAFICOS = f"{PASTA_SAIDA}/graficos"
os.makedirs(PASTA_GRAFICOS, exist_ok=True)
os.makedirs(PASTA_SAIDA, exist_ok=True)

def salvar_csv(df, nome):
    df.to_csv(
        f"{PASTA_SAIDA}/{nome}",
        index=False,
        sep=";",
        decimal=",",
        encoding="utf-8-sig"
    )
    
colunas = [
    "age", "workclass", "fnlwgt", "education", "education_num",
    "marital_status", "occupation", "relationship", "race", "sex",
    "capital_gain", "capital_loss", "hours_per_week", "native_country",
    "income"
]

df = pd.read_csv(
    ARQUIVO_ENTRADA,
    header=None,
    names=colunas,
    skipinitialspace=True,
    na_values=["?"]
)

for coluna in df.columns:
    if df[coluna].dtype == "object":
        df[coluna] = df[coluna].astype(str).str.strip()
df.replace({"nan": np.nan}, inplace=True)

if df["relationship"].nunique() != 3:

    df.loc[df["relationship"].isin(["Husband", "Wife"]), "relationship"] = "Married"
    df.loc[df["relationship"].isin(["Own-child", "Not-in-family", "Unmarried"]), "relationship"] = "Unmarried"

    new_relationship = df.groupby("relationship").size().reset_index(name="quantidade")
    salvar_csv(new_relationship, "relationship_recategorizado.csv")

visao_geral = pd.DataFrame({
    "coluna": df.columns,
    "tipo": [str(df[c].dtype) for c in df.columns],
    "qtd_nulos": [df[c].isna().sum() for c in df.columns],
    "qtd_unicos": [df[c].nunique(dropna=True) for c in df.columns]
})

salvar_csv(visao_geral, "visao_geral_dataset.csv")

# =========================
# TRATAMENTO DE DUPLICATAS
# =========================

qtd_duplicatas_antes = df.duplicated().sum()

salvar_csv(
    pd.DataFrame({"qtd_duplicatas_antes": [qtd_duplicatas_antes]}),
    "duplicatas.csv"
)

df_duplicatas = df[df.duplicated()].copy()
salvar_csv(df_duplicatas, "linhas_duplicadas_removidas.csv")
df = df.drop_duplicates(keep="first").reset_index(drop=True)
qtd_duplicatas_depois = df.duplicated().sum()

salvar_csv(
    pd.DataFrame({
        "qtd_duplicatas_antes": [qtd_duplicatas_antes],
        "qtd_duplicatas_depois": [qtd_duplicatas_depois],
        "qtd_linhas_apos_remocao": [len(df)]
    }),
    "resumo_tratamento_duplicatas.csv"
)

print("Duplicatas antes:", qtd_duplicatas_antes)
print("Duplicatas depois:", qtd_duplicatas_depois)

df = df.drop(columns=["education"])
df = df.drop(columns=["sex", "race"])
colunas_categoricas_com_nulo = [
    c for c in df.select_dtypes(include=["object"]).columns
    if c != "income"
]

df[colunas_categoricas_com_nulo] = df[colunas_categoricas_com_nulo].fillna("Unknown")
df["age_group"] = pd.cut(df["age"], bins=[16, 25, 35, 45, 55, 100],
                         labels=["17-25", "26-35", "36-45", "46-55", "56+"])
df["hours_group"] = pd.cut(df["hours_per_week"], bins=[0, 20, 40, 60, 100],
                           labels=["<=20", "21-40", "41-60", "60+"])
df["capital_gain_log"] = np.log1p(df["capital_gain"])
df["capital_loss_log"] = np.log1p(df["capital_loss"])
salvar_csv(df, "adult_tratado.csv")

distribuicao_target = df["income"].value_counts(dropna=False).reset_index()
distribuicao_target.columns = ["income", "quantidade"]
salvar_csv(distribuicao_target, "distribuicao_target.csv")
y = df["income"].replace({"<=50K": 0, ">50K": 1, "<=50K.": 0, ">50K.": 1})
X = df.drop(columns=["income"])
X_analise = X.copy()
num_cols = X.select_dtypes(include=["int64", "float64"]).columns.tolist()
cat_cols = X.select_dtypes(include=["object", "category"]).columns.tolist()

salvar_csv(pd.DataFrame({
    "numericas": pd.Series(num_cols),
    "categoricas": pd.Series(cat_cols)
}), "schema_colunas.csv")

num_pipe = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

cat_pipe = Pipeline([
    ("imputer", SimpleImputer(strategy="constant", fill_value="Unknown")),
    ("onehot", OneHotEncoder(handle_unknown="ignore"))
])

preprocessador = ColumnTransformer([
    ("numericas", num_pipe, num_cols),
    ("categoricas", cat_pipe, cat_cols)
])
X_train, X_test, y_train, y_test, X_train_raw, X_test_raw = train_test_split(
    X, y, X_analise, test_size=0.2, stratify=y, random_state=42
)
def calcular_metricas(nome_modelo, y_true, y_pred, y_prob):
    return {
        "modelo": nome_modelo,
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1_score": f1_score(y_true, y_pred, zero_division=0),
        "roc_auc": roc_auc_score(y_true, y_prob)
    }
modelo_log = Pipeline([
    ("prep", preprocessador),
    ("clf", LogisticRegression(max_iter=1000, class_weight="balanced"))
])

modelo_log.fit(X_train, y_train.astype(int))
pred_log = modelo_log.predict(X_test)
prob_log = modelo_log.predict_proba(X_test)[:, 1]

metricas_log = calcular_metricas("LogisticRegression", y_test.astype(int), pred_log, prob_log)

salvar_csv(pd.DataFrame(confusion_matrix(y_test.astype(int), pred_log)), "matriz_confusao_logistica.csv")
salvar_csv(pd.DataFrame(classification_report(y_test.astype(int), pred_log, output_dict=True)).transpose(), "classification_report_logistica.csv")
salvar_csv(pd.DataFrame(cross_val_score(modelo_log, X_train, y_train.astype(int), cv=5, scoring="f1")), "cross_validation_logistica.csv")

modelo_rf = Pipeline([
    ("prep", preprocessador),
    ("clf", RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=-1))
])

modelo_rf.fit(X_train, y_train.astype(int))
pred_rf = modelo_rf.predict(X_test)
prob_rf = modelo_rf.predict_proba(X_test)[:, 1]

metricas_rf = calcular_metricas("RandomForest", y_test.astype(int), pred_rf, prob_rf)

salvar_csv(pd.DataFrame(confusion_matrix(y_test.astype(int), pred_rf)), "matriz_confusao_random_forest.csv")
salvar_csv(pd.DataFrame(classification_report(y_test.astype(int), pred_rf, output_dict=True)).transpose(), "classification_report_random_forest.csv")
salvar_csv(pd.DataFrame(cross_val_score(modelo_rf, X_train, y_train.astype(int), cv=5, scoring="f1")), "cross_validation_random_forest.csv")

metricas_df = pd.DataFrame([metricas_log, metricas_rf])
salvar_csv(metricas_df, "metricas_modelos.csv")
metricas_df = pd.DataFrame([metricas_log, metricas_rf])
salvar_csv(metricas_df, "metricas_modelos.csv")

predicoes_teste = X_test_raw.copy()
predicoes_teste["y_real"] = y_test.values
predicoes_teste["pred_logistica"] = pred_log
predicoes_teste["prob_logistica"] = prob_log
predicoes_teste["pred_random_forest"] = pred_rf
predicoes_teste["prob_random_forest"] = prob_rf

salvar_csv(predicoes_teste, "predicoes_teste.csv")

feature_names = modelo_rf.named_steps["prep"].get_feature_names_out()
importancias = modelo_rf.named_steps["clf"].feature_importances_

importancia_variaveis = pd.DataFrame({
    "feature": feature_names,
    "importance": importancias
}).sort_values(by="importance", ascending=False)

salvar_csv(importancia_variaveis, "importancia_variaveis_rf.csv")
salvar_csv(df.groupby("income")["age"].describe().reset_index(), "idade_por_classe.csv")
salvar_csv(df.groupby("income")["hours_per_week"].describe().reset_index(), "horas_por_classe.csv")
salvar_csv(pd.crosstab(df["occupation"], df["income"]).reset_index(), "ocupacao_por_classe.csv")
salvar_csv(pd.crosstab(df["education_num"], df["income"]).reset_index(), "escolaridade_por_classe.csv")
print("CSV gerados com padrão Excel BR (;) e decimal (,)")

# =========================
# CONFIGURAÇÃO GLOBAL
# =========================

sns.set_theme(style="whitegrid")

plt.rcParams.update({
    "font.size": 8,
    "axes.titlesize": 10,
    "axes.labelsize": 8,
    "xtick.labelsize": 7,
    "ytick.labelsize": 7,
    "legend.fontsize": 7,
    "figure.titlesize": 11
})

def salvar_fig(nome):
    plt.tight_layout()
    plt.savefig(
        f"{PASTA_GRAFICOS}/{nome}",
        dpi=300,
        bbox_inches="tight"
    )
    plt.close()


# =========================
# LEITURA DOS ARQUIVOS
# =========================

df = pd.read_csv(f"{PASTA_SAIDA}/adult_tratado.csv", sep=";", decimal=",")
metricas = pd.read_csv(f"{PASTA_SAIDA}/metricas_modelos.csv", sep=";", decimal=",")
imp = pd.read_csv(f"{PASTA_SAIDA}/importancia_variaveis_rf.csv", sep=";", decimal=",")
idade = pd.read_csv(f"{PASTA_SAIDA}/idade_por_classe.csv", sep=";", decimal=",")
horas = pd.read_csv(f"{PASTA_SAIDA}/horas_por_classe.csv", sep=";", decimal=",")

cm_log = pd.read_csv(f"{PASTA_SAIDA}/matriz_confusao_logistica.csv", sep=";", decimal=",")
cm_rf = pd.read_csv(f"{PASTA_SAIDA}/matriz_confusao_random_forest.csv", sep=";", decimal=",")

ocupacao = pd.read_csv(f"{PASTA_SAIDA}/ocupacao_por_classe.csv", sep=";", decimal=",")
escolaridade = pd.read_csv(f"{PASTA_SAIDA}/escolaridade_por_classe.csv", sep=";", decimal=",")


# =========================
# 1. DISTRIBUIÇÃO DA RENDA
# =========================

plt.figure(figsize=(5, 3))
sns.countplot(data=df, x="income")
plt.title("Distribuição da renda")
plt.xlabel("Classe de renda")
plt.ylabel("Quantidade")
salvar_fig("01_distribuicao_renda.png")


# =========================
# 2. IDADE POR RENDA
# =========================

plt.figure(figsize=(5, 3))
sns.boxplot(data=df, x="income", y="age")
plt.title("Idade por classe de renda")
plt.xlabel("Classe de renda")
plt.ylabel("Idade")
salvar_fig("02_idade_por_renda.png")


# =========================
# 3. HORAS POR RENDA
# =========================

plt.figure(figsize=(5, 3))
sns.boxplot(data=df, x="income", y="hours_per_week")
plt.title("Horas trabalhadas por renda")
plt.xlabel("Classe de renda")
plt.ylabel("Horas por semana")
salvar_fig("03_horas_por_renda.png")


# =========================
# 4. ESCOLARIDADE X RENDA
# =========================

colunas_income = [c for c in escolaridade.columns if c != "education_num"]

esc_plot = escolaridade.copy()
esc_plot = esc_plot.sort_values("education_num")

ax = esc_plot.set_index("education_num")[colunas_income].plot(
    kind="bar",
    stacked=True,
    figsize=(7, 3.5),
    width=0.85
)
plt.title("Escolaridade x renda")
plt.xlabel("Education Num")
plt.ylabel("Quantidade")
plt.xticks(rotation=0)
plt.legend(title="Income", loc="upper left", bbox_to_anchor=(1.01, 1))
salvar_fig("04_escolaridade_renda.png")


# =========================
# 5. TOP 15 IMPORTÂNCIAS
# =========================

top15 = imp.head(15).copy()

plt.figure(figsize=(7, 4.5))
sns.barplot(data=top15, x="importance", y="feature")
plt.title("Top 15 variáveis mais importantes - Random Forest")
plt.xlabel("Importância")
plt.ylabel("Variável")
salvar_fig("05_importancia_variaveis_rf.png")


# =========================
# 6. MATRIZ DE CONFUSÃO - LOGÍSTICA
# =========================

plt.figure(figsize=(4, 3))
sns.heatmap(cm_log, annot=True, fmt=".0f", cmap="Blues", cbar=False)
plt.title("Matriz de confusão - Logística")
plt.xlabel("Predito")
plt.ylabel("Real")
salvar_fig("06_matriz_confusao_logistica.png")


# =========================
# 7. MATRIZ DE CONFUSÃO - RANDOM FOREST
# =========================

plt.figure(figsize=(4, 3))
sns.heatmap(cm_rf, annot=True, fmt=".0f", cmap="Greens", cbar=False)
plt.title("Matriz de confusão - Random Forest")
plt.xlabel("Predito")
plt.ylabel("Real")
salvar_fig("07_matriz_confusao_rf.png")


# =========================
# 8. COMPARAÇÃO DE MODELOS
# =========================

metricas_plot = metricas.set_index("modelo")[["accuracy", "precision", "recall", "f1_score", "roc_auc"]]

ax = metricas_plot.plot(kind="bar", figsize=(7, 3.5), width=0.8)
plt.title("Comparação de métricas dos modelos")
plt.xlabel("Modelo")
plt.ylabel("Score")
plt.xticks(rotation=0)
plt.legend(loc="upper left", bbox_to_anchor=(1.01, 1))
salvar_fig("08_comparacao_modelos.png")

# =========================
# 11. OCUPAÇÃO X RENDA
# =========================

colunas_occ = [c for c in ocupacao.columns if c != "occupation"]

occ_plot = ocupacao.copy()
occ_plot["total"] = occ_plot[colunas_occ].sum(axis=1)
occ_plot = occ_plot.sort_values("total", ascending=False).head(12)

ax = occ_plot.set_index("occupation")[colunas_occ].plot(
    kind="bar",
    stacked=True,
    figsize=(8, 4),
    width=0.85
)
plt.title("Top 12 ocupações x renda")
plt.xlabel("Ocupação")
plt.ylabel("Quantidade")
plt.xticks(rotation=35, ha="right")
plt.legend(title="Income", loc="upper left", bbox_to_anchor=(1.01, 1))
salvar_fig("11_ocupacao_renda.png")

print("Gráficos gerados com layout otimizado.")