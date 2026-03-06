import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from itertools import product
from sklearn.metrics import confusion_matrix, accuracy_score
import warnings

warnings.filterwarnings("ignore")

# ==========================================
# 1. FUNÇÕES DE PERTINÊNCIA
# ==========================================
def triangular(x, parametros):
    a, b, c = parametros
    return max(min(((x-a)/(b-a)), ((c-x)/(c-b))), 0)

def gaussiana(x, parametros):
    media, dp = parametros
    return np.exp((-(x-media) **2)/(2*dp**2))

def singleton(x, parametro):
    return int(x == parametro)

# ==========================================
# 2. CLASSES E FUNÇÕES AUXILIARES
# ==========================================
class ConjuntoFuzzy(object):
    def __init__(self, nome, funcao, parametros, ponto_medio):
        self.nome = nome
        self.funcao = funcao
        self.parametros = parametros
        self.ponto_medio = ponto_medio

    def pertinencia(self, x):
        return self.funcao(x, self.parametros)

    def plot(self, eixo, intervalo):
        eixo.plot(intervalo, [self.pertinencia(k) for k in intervalo])

    def __str__(self):
        return "{}({})".format(self.nome, self.parametros)


def plot_conjuntos(eixo, conjuntos, intervalo):
    ticks = []
    ticks_names = []
    for nome, conj in conjuntos.items():
        conj.plot(eixo, intervalo)
        ticks.append(conj.ponto_medio)
        ticks_names.append(str(round(conj.ponto_medio, 2)) + "\n" + nome)

    eixo.set_xticks(ticks)
    eixo.set_xticklabels(ticks_names)


def formatar_regras(regras, X, Y):
    for precedente, consequentes in regras.items():
        if len(X) == 1:
            precedente_str = f"SE {X[0]} = {precedente[0]}"
        else:
            precedente_parts = [f"{X[i]} = {precedente[i]}" for i in range(len(X))]
            precedente_str = "SE " + " E ".join(precedente_parts)

        consequente_parts = []
        consequentes_ordenados = sorted(consequentes.items(), key=lambda item: item[1], reverse=True)

        for nome, peso in consequentes_ordenados:
            peso_formatado = f"{nome}({peso:.2f})"
            consequente_parts.append(peso_formatado)

        consequente_str = f" ENTÃO {Y} = " + " + ".join(consequente_parts)
        print(precedente_str + consequente_str)

# ==========================================
# 3. NÚCLEO DO SISTEMA FUZZY (INDUÇÃO E INFERÊNCIA)
# ==========================================
def inducao(dados, X, Y, conjuntos):
    dados_fuzzificados = []
    for indice in dados.index:
        linha = dados.loc[indice]
        linha_fuzzy = {}
        for variavel in conjuntos.keys():
            linha_fuzzy[variavel] = []
            for nome, conj in conjuntos[variavel].items():
                if conj.pertinencia(linha[variavel]) > 0:
                    linha_fuzzy[variavel].append(nome)
        dados_fuzzificados.append(linha_fuzzy)

    regras = {}
    for linha in dados_fuzzificados:
        x = [linha[k] for k in X]
        y = linha[Y]
        for precedente in product(*x):
            for consequente in y:
                if precedente not in regras:
                    regras[precedente] = {consequente: 1}
                else:
                    if consequente not in regras[precedente]:
                        regras[precedente][consequente] = 1
                    else:
                        regras[precedente][consequente] += 1

    for precedente in regras.keys():
        total = np.sum([regras[precedente][k] for k in regras[precedente].keys()])
        for k in regras[precedente].keys():
            regras[precedente][k] = regras[precedente][k] / total

    return regras


def inferencia_regressao(dado, X, Y, conjuntos, regras):
    xfuzzy = {}
    for variavel in X:
        xfuzzy[variavel] = {}
        for nome, conj in conjuntos[variavel].items():
            pert = conj.pertinencia(dado[variavel])
            if pert > 0:
                xfuzzy[variavel][nome] = pert

    regras_ativadas = {}
    conj = []
    for variavel in X:
        conj.append([k for k in xfuzzy[variavel].keys()])

    for precedente in product(*conj):
        if precedente in regras:
            consequente = 0
            regras_ativadas[precedente] = {}
            for yfuzzy in regras[precedente].keys():
                consequente += conjuntos[Y][yfuzzy].ponto_medio * regras[precedente][yfuzzy]
            regras_ativadas[precedente]['centro'] = consequente

            ativacao = []
            for contador, conjunto in enumerate(precedente):
                ativacao.append(xfuzzy[X[contador]][conjunto])
            regras_ativadas[precedente]['ativacao'] = np.min(ativacao)

    denominador = 0
    numerador = 0
    for regra in regras_ativadas.keys():
        denominador += regras_ativadas[regra]['ativacao']
        numerador += regras_ativadas[regra]['ativacao'] * regras_ativadas[regra]['centro']

    if denominador == 0:
        return 0
    return numerador / denominador


def inferencia_classificacao(dados, X, Y, conjuntos, regras, distribuicao=False):
    xfuzzy = {} 
    for variavel in X:
        xfuzzy[variavel] = {}
        for nome, conj in conjuntos[variavel].items(): 
            pert = conj.pertinencia(dados[variavel]) 
            if pert > 0:
                xfuzzy[variavel][nome] = pert 
    
    regras_ativadas = {} 
    conj = []
    for variavel in X:
        conj.append([k for k in xfuzzy[variavel].keys()])
    
    for precedente in product(*conj):
        if precedente in regras:
            regras_ativadas[precedente] = regras[precedente]
            ativacao = []
            for contador, conjunto in enumerate(precedente): 
                ativacao.append(xfuzzy[X[contador]][conjunto]) 
            regras_ativadas[precedente]['ativacao'] = np.min(ativacao)

    classificacao = {} 
    normalizacao = 0.0
    
    for precedente, consequente in regras_ativadas.items():
        normalizacao += regras_ativadas[precedente]['ativacao']
        for classe, peso in consequente.items():
            if classe != 'ativacao':
                if classe not in classificacao:
                    classificacao[classe] = peso * regras_ativadas[precedente]['ativacao']
                else:
                    classificacao[classe] += peso * regras_ativadas[precedente]['ativacao']

    if normalizacao > 0:
        for classe in classificacao.keys():
            classificacao[classe] = classificacao[classe] / normalizacao
    
    if distribuicao:
        return classificacao
    else:
        if classificacao:
            return max(classificacao, key=lambda k: classificacao[k])
        else:
            return None 

# ==========================================
# 4. EXECUÇÃO DOS TESTES
# ==========================================
if __name__ == "__main__":
    
    # ---------------------------------------------------------
    # PARTE 1: EXEMPLO DE REGRESSÃO
    # ---------------------------------------------------------
    print("="*50)
    print("INICIANDO TESTE DE REGRESSÃO")
    print("="*50)
    
    # Gerando dados fictícios
    x_reg = [k for k in np.arange(-3 * np.pi, 3 * np.pi, 0.2)]
    y_reg = [k**2 * np.exp(np.sin(k)) for k in x_reg]
    df_reg = pd.DataFrame({'x': x_reg, 'y': y_reg})
    
    # Criando conjuntos Fuzzy para a Regressão
    conjuntos_reg = {
        'x': {
            'Esquerda': ConjuntoFuzzy("Esquerda", triangular, [-10, -5, 0], -5),
            'Centro': ConjuntoFuzzy("Centro", triangular, [-5, 0, 5 ], 0),
            'Direita': ConjuntoFuzzy("Direita", triangular, [0, 5, 10], 5),
        },
        'y': {
            'Alto': ConjuntoFuzzy("Alto", gaussiana, [175,2], 175),
            'Médio': ConjuntoFuzzy("Médio", gaussiana, [100, 2], 100),
            'Baixo': ConjuntoFuzzy("Baixo", gaussiana, [0, 2], 0),
        }
    }
    
    # Indução e Inferência
    regras_reg = inducao(df_reg, ['x'], 'y', conjuntos_reg)
    prever_reg = lambda i: inferencia_regressao(df_reg.iloc[i], ['x'], 'y', conjuntos_reg, regras_reg)
    yy_reg = [prever_reg(k) for k in range(len(df_reg.index))]
    
    # Plotando o resultado da Regressão
    plt.figure(figsize=(8, 4))
    plt.plot(x_reg, y_reg, label="Real")
    plt.plot(x_reg, yy_reg, label="Previsto (Fuzzy)", linestyle="--")
    plt.title("Regressão Fuzzy")
    plt.legend()
    print("Feche a janela do gráfico de Regressão para continuar para a Classificação...")
    plt.show()

    # ---------------------------------------------------------
    # PARTE 2: EXEMPLO DE CLASSIFICAÇÃO (DATASET IRIS)
    # ---------------------------------------------------------
    print("\n" + "="*50)
    print("INICIANDO TESTE DE CLASSIFICAÇÃO (IRIS)")
    print("="*50)
    
    # Baixando e preparando o Dataset
    print("Baixando dataset Iris...")
    url = 'https://archive.ics.uci.edu/ml/machine-learning-databases/iris/iris.data'
    df_iris = pd.read_csv(url, names=["sepal_length", "sepal_width", "petal_length", "petal_width", "class"])
    
    def codigos(classe):
        if classe == 'Iris-setosa': return 1
        elif classe == 'Iris-virginica': return 2
        else: return 3

    df_iris['CLASSE'] = [codigos(k) for k in df_iris['class'].values]
    
    X_iris = ["sepal_length", "sepal_width", "petal_length", "petal_width"]
    Y_iris = "CLASSE"
    
    # Criando os conjuntos Fuzzy dinamicamente
    num_conjuntos = 5
    conjuntos_iris = {}
    for x in X_iris:
        _min = np.min(df_iris[x].values)
        _max = np.max(df_iris[x].values)
        centros = [k for k in np.linspace(_min, _max, num_conjuntos)]
        conj = {}
        for k in range(num_conjuntos):
            conj[x + str(k)] = ConjuntoFuzzy(x + str(k), gaussiana, [centros[k], 0.05], centros[k])
        conjuntos_iris[x] = conj
        
    conjuntos_iris[Y_iris] = {
        'Iris-setosa': ConjuntoFuzzy('Iris-setosa', singleton, 1, 1), 
        'Iris-virginica': ConjuntoFuzzy('Iris-virginica', singleton, 2, 2), 
        'Iris-versicolor': ConjuntoFuzzy('Iris-versicolor', singleton, 3, 3) 
    }
    
    print("Realizando indução de regras (Isso pode levar alguns segundos)...")
    regras_iris = inducao(df_iris, X_iris, Y_iris, conjuntos_iris)
    
    print("Realizando inferência nas instâncias...")
    gerar_iris = lambda i: inferencia_classificacao(df_iris.iloc[i], X_iris, Y_iris, conjuntos_iris, regras_iris)
    y_previsto = [gerar_iris(k) for k in range(len(df_iris.index))]
    
    y_real = df_iris['class'].values 
    
    print("\n--- RESULTADOS DA CLASSIFICAÇÃO ---")
    print("Matriz de Confusão:")
    print(confusion_matrix(y_real, y_previsto))
    print(f"\nAcurácia do Modelo Fuzzy: {accuracy_score(y_real, y_previsto) * 100:.2f}%")