import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report,
    f1_score
)

# ==================================================
# CARREGAR DATASET
# ==================================================

df = pd.read_csv("retail_black_friday_sales_100k.csv")

print("\nDATASET CARREGADO COM SUCESSO\n")

print(df.head())

# ==================================================
# VARIÁVEIS DE ENTRADA
# ==================================================

features = [
    'gender',
    'city',
    'customer_segment',
    'original_price',
    'discount_pct',
    'final_price',
    'quantity',
    'purchase_amount',
    'purchase_hour',
    'is_weekend',
    'is_black_friday'
]

X = df[features]

# ==================================================
# PREPROCESSAMENTO
# ==================================================

categoricas = [
    'gender',
    'city',
    'customer_segment'
]

preprocessor = ColumnTransformer(
    transformers=[
        (
            'cat',
            OneHotEncoder(handle_unknown='ignore'),
            categoricas
        )
    ],
    remainder='passthrough'
)

# ==================================================
# FUNÇÃO DE MÉTRICAS
# ==================================================

def calcular_metricas(cm):

    sensibilidades = []
    especificidades = []

    for i in range(len(cm)):

        TP = cm[i, i]

        FN = cm[i, :].sum() - TP

        FP = cm[:, i].sum() - TP

        TN = cm.sum() - TP - FN - FP

        sens = TP / (TP + FN) if (TP + FN) > 0 else 0

        esp = TN / (TN + FP) if (TN + FP) > 0 else 0

        sensibilidades.append(sens)

        especificidades.append(esp)

    return (
        np.mean(sensibilidades),
        np.mean(especificidades)
    )

# ==================================================
# TREINAMENTO
# ==================================================

def treinar_modelo(alvo):

    print("\n")
    print("=" * 70)
    print(f"TREINANDO MODELO: {alvo}")
    print("=" * 70)

    y = df[alvo]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    modelo = Pipeline([
        ('prep', preprocessor),
        ('rf', RandomForestClassifier(
            n_estimators=200,
            random_state=42
        ))
    ])

    modelo.fit(X_train, y_train)

    y_pred = modelo.predict(X_test)

    acc = accuracy_score(
        y_test,
        y_pred
    )

    f1 = f1_score(
        y_test,
        y_pred,
        average='weighted'
    )

    cm = confusion_matrix(
        y_test,
        y_pred
    )

    sensibilidade, especificidade = calcular_metricas(cm)

    print(f"\nAcurácia Global: {acc:.4f}")

    print(f"F1-Score: {f1:.4f}")

    print(f"Sensibilidade: {sensibilidade:.4f}")

    print(f"Especificidade: {especificidade:.4f}")

    print("\nRelatório de Classificação:\n")

    print(
        classification_report(
            y_test,
            y_pred
        )
    )

    print("\nMatriz de Confusão:\n")

    print(cm)

    plt.figure(figsize=(8, 6))

    sns.heatmap(
        cm,
        annot=True,
        fmt='d',
        cmap='Blues'
    )

    plt.title(f"Matriz de Confusão - {alvo}")

    plt.xlabel("Previsto")

    plt.ylabel("Real")

    plt.tight_layout()

    plt.show()

    return modelo

# ==================================================
# TREINAR MODELOS
# ==================================================

modelo_categoria = treinar_modelo(
    'product_category'
)

modelo_pagamento = treinar_modelo(
    'payment_method'
)

modelo_idade = treinar_modelo(
    'age_group'
)

# ==================================================
# SISTEMA INTELIGENTE
# ==================================================

print("\n")
print("=" * 70)
print("DEMONSTRAÇÃO DO SISTEMA INTELIGENTE")
print("=" * 70)

nova_venda = pd.DataFrame([{
    'gender': 'Male',
    'city': 'New York',
    'customer_segment': 'Premium',
    'original_price': 500,
    'discount_pct': 20,
    'final_price': 400,
    'quantity': 2,
    'purchase_amount': 800,
    'purchase_hour': 18,
    'is_weekend': 1,
    'is_black_friday': 1
}])

# ==================================================
# PREVISÃO PRODUTO
# ==================================================

categoria = modelo_categoria.predict(
    nova_venda
)[0]

certeza_categoria = max(
    modelo_categoria.predict_proba(
        nova_venda
    )[0]
)

# ==================================================
# PREVISÃO PAGAMENTO
# ==================================================

pagamento = modelo_pagamento.predict(
    nova_venda
)[0]

certeza_pagamento = max(
    modelo_pagamento.predict_proba(
        nova_venda
    )[0]
)

# ==================================================
# PREVISÃO IDADE
# ==================================================

idade = modelo_idade.predict(
    nova_venda
)[0]

certeza_idade = max(
    modelo_idade.predict_proba(
        nova_venda
    )[0]
)

# ==================================================
# RESULTADO
# ==================================================

print("\n")

print("RESULTADO DA INFERÊNCIA")

print("\nCategoria do Produto:")

print(categoria)

print(
    f"Certeza: {certeza_categoria*100:.2f}%"
)

print("\nForma de Pagamento:")

print(pagamento)

print(
    f"Certeza: {certeza_pagamento*100:.2f}%"
)

print("\nFaixa Etária:")

print(idade)

print(
    f"Certeza: {certeza_idade*100:.2f}%"
)

print("\nFIM DO PROGRAMA")