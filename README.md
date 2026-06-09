# Airfare Predictor / FairFly

Sistema inteligente de predição de preços de passagens aéreas e recomendação
de janela de compra. Utiliza dados históricos de tarifas aéreas do
Departamento de Transportes dos EUA (BTS/DB1B) para treinar modelos de
regressão e disponibilizar estimativas de preço e conselhos de compra através
de uma API FastAPI e interface Streamlit.

## Objetivo

Auxiliar viajantes a decidir **quando comprar** passagens aéreas e **quanto
esperar pagar**, comparando rotas, companhias e janelas de compra com base em
dados históricos reais. O sistema também permite que cientistas de dados
insiram novos dados e re-treinem os modelos para melhorar a acurácia.

## Estrutura do Projeto

```
airfare-predictor/
├── data/
│   └── df_2025_clean.parquet      ← dataset limpo (~451k registros)
├── notebooks/
│   └── 01_EDA.ipynb               ← análise exploratória (não usado em produção)
├── src/
│   ├── config.py                  ← constantes e caminhos (pathlib relativo)
│   ├── data.py                    ← carregamento do dataset com validação
│   ├── features.py                ← ColumnTransformer (OneHotEncoder + StandardScaler)
│   ├── train.py                   ← treinamento de LR, RF, XGBoost + seleção do melhor
│   ├── evaluate.py                ← métricas, 4 gráficos diagnósticos, relatório
│   └── recommend.py               ← predição de preço e recomendação de janela
├── api/
│   └── main.py                    ← FastAPI (3 endpoints)
├── app/
│   └── streamlit_app.py           ← interface web Streamlit
├── models/
│   ├── model.joblib               ← pipeline completo do melhor modelo treinado
│   └── .gitkeep
├── reports/
│   ├── metrics.json               ← métricas dos 3 modelos
│   ├── leaderboard.csv            ← tabela comparativa
│   ├── evaluation_summary.md      ← relatório detalhado
│   └── figures/                   ← 4 gráficos diagnósticos (PNG)
├── tests/
│   └── test_smoke.py              ← 14 testes de fumaça (imports + arquivos)
├── Dockerfile.api                 ← container do FastAPI
├── Dockerfile.app                 ← container do Streamlit
├── docker-compose.yml             ← orquestração dos dois serviços
├── .dockerignore                  ← exclusões para build Docker
├── requirements.txt               ← dependências fixadas
├── .env.example                   ← template de variáveis de ambiente
├── .gitignore
├── AGENTS.md                      ← instruções para agentes de IA
└── README.md
```

## Stack Tecnológica

| Camada      | Tecnologia                              |
|-------------|-----------------------------------------|
| Linguagem   | Python 3.12                             |
| ML          | scikit-learn, XGBoost                   |
| API         | FastAPI + uvicorn                       |
| UI          | Streamlit                               |
| Dados       | pandas, numpy, pyarrow                  |
| Container   | Docker, docker-compose                  |
| Testes      | pytest                                  |

## Features

| Feature       | Descrição                              | Tipo        |
|---------------|----------------------------------------|-------------|
| RpMonth       | Mês do relatório/emissão (1–12)        | Numérico    |
| SchFlMo_1     | Mês do voo (1–12)                      | Numérico    |
| Apt_1         | Aeroporto de origem (código IATA)      | Categórico  |
| Apt_2         | Aeroporto de destino (código IATA)     | Categórico  |
| CityMktID_1   | ID do mercado de origem                | Categórico  |
| CityMktID_2   | ID do mercado de destino               | Categórico  |
| CouponSeg     | Número de segmentos do voo             | Numérico    |
| MktCarrier_1  | Companhia aérea (código IATA)          | Categórico  |
| PurWinGrp     | Grupo de janela de compra              | Categórico  |

**Target**: TotalAmt (preço da passagem em USD)

### Valores de PurWinGrp

| Código | Descrição              |
|--------|------------------------|
| 21AP   | 21 dias (advance purchase) |
| 2290   | 22–90 dias             |
| 91UP   | 91+ dias               |

## Setup Local

### Pré-requisitos

- Python 3.12+
- pip

### 1. Clonar e entrar no diretório

```bash
git clone <repo-url> airfare-predictor
cd airfare-predictor
```

### 2. Criar e ativar ambiente virtual

**Linux/macOS:**
```bash
python -m venv .venv
source .venv/bin/activate
```

**Windows (PowerShell):**
```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

### 3. Instalar dependências

```bash
pip install -r requirements.txt
```

### 4. Treinar o modelo

```bash
python -m src.train
```

O script:
1. Carrega o dataset (`data/df_2025_clean.parquet`)
2. Separa features (X) e target (y)
3. Divide em treino (80%) e teste (20%)
4. Constrói um pré-processador (OneHotEncoder + StandardScaler)
5. Treina **LinearRegression**, **RandomForest** (100 árvores) e **XGBoost** (300 árvores, lr=0.05)
6. Seleciona o melhor modelo por **menor MAE**
7. Salva em `models/model.joblib`, métricas em `reports/metrics.json` e `reports/leaderboard.csv`

### 5. Avaliar o modelo

```bash
python -m src.evaluate
```

Gera 4 gráficos em `reports/figures/` e um relatório em `reports/evaluation_summary.md`.

### 6. Iniciar a API

```bash
uvicorn api.main:app --host 0.0.0.0 --port 8000
```

Endpoints:

| Método | Rota          | Descrição                     |
|--------|---------------|-------------------------------|
| GET    | `/health`     | Verifica status e modelo      |
| POST   | `/predict`    | Estima preço da passagem      |
| POST   | `/recommend`  | Recomenda melhor janela       |

Testar com curl:

```bash
# Health check
curl http://localhost:8000/health

# Predict
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "RpMonth": 6,
    "SchFlMo_1": 7,
    "Apt_1": "JFK",
    "Apt_2": "LAX",
    "CityMktID_1": 31703,
    "CityMktID_2": 32575,
    "CouponSeg": 1,
    "MktCarrier_1": "AA",
    "PurWinGrp": "21AP"
  }'

# Recommend
curl -X POST http://localhost:8000/recommend \
  -H "Content-Type: application/json" \
  -d '{
    "RpMonth": 6,
    "SchFlMo_1": 7,
    "Apt_1": "JFK",
    "Apt_2": "LAX",
    "CityMktID_1": 31703,
    "CityMktID_2": 32575,
    "CouponSeg": 1,
    "MktCarrier_1": "AA",
    "PurWinGrp": "21AP"
  }'
```

### 7. Iniciar o Streamlit

Em outro terminal:

```bash
streamlit run app/streamlit_app.py
```

Acessar http://localhost:8501.

### 8. Executar testes

```bash
python -m pytest tests/test_smoke.py -v
```

## Docker

Os arquivos `Dockerfile.api`, `Dockerfile.app`, `docker-compose.yml` e
`.dockerignore` foram criados e estão prontos para uso.

### Comando esperado

```bash
docker compose up --build
```

| Serviço | URL                      | Descrição                |
|---------|--------------------------|--------------------------|
| api     | http://localhost:8000     | API FastAPI              |
| app     | http://localhost:8501     | Interface Streamlit      |

O serviço `api` carrega o modelo de `models/model.joblib` na inicialização.
O serviço `app` conecta-se à API via `API_URL=http://api:8000`.

O diretório `models/` é montado como volume somente-leitura, permitindo
substituir `model.joblib` sem reconstruir a imagem.

### Status da validação

**Pendente** — o Docker não pôde ser testado neste ambiente porque o Docker
Desktop não está disponível na distribuição WSL atual. Para validar em
Windows:

1. Abrir o Docker Desktop.
2. Ir em **Settings → Resources → WSL Integration**.
3. Ativar a integração para a distribuição Ubuntu.
4. Aplicar e reiniciar o Docker Desktop.
5. Executar `docker compose up --build` no diretório do projeto.

Após a validação, o status poderá ser atualizado para "validado".

### Parar

```bash
docker compose down
```

## Desempenho do Modelo (XGBoost)

| Métrica | Valor |
|---------|-------|
| MAE     | ~$147 |
| RMSE    | ~$233 |
| R²      | ~0.35 |
| MAPE    | ~50%  |

Resultados variam conforme a divisão treino/teste. Consulte
`reports/evaluation_summary.md` para a execução mais recente.

## Limitações

1. **Cobertura temporal**: O dataset contém apenas dados de 2025. Variações
   sazonais ou tendências anuais podem não generalizar para 2026+.

2. **Abrangência de features**: Não inclui variáveis econômicas externas
   (preço de combustível, câmbio, inflação) ou sinais de demanda em tempo
   real.

3. **Amostragem**: BTS/DB1B é uma amostra de 10% dos bilhetes domésticos
   dos EUA. Rotas ou companhias pouco frequentes podem estar
   sub-representadas.

4. **Eventos em tempo real**: O modelo não captura greves, desastres
   naturais, liquidações relâmpago ou outros eventos que distorcem preços
   temporariamente.

5. **Cardinalidade categórica**: Combinações raras de aeroporto/companhia
   são agrupadas como "infrequentes" pelo pré-processador, o que pode
   reduzir a acurácia em rotas de baixa frequência.

6. **Apenas mercado doméstico dos EUA**: Os dados DB1B cobrem exclusivamente
   voos domésticos americanos. Não há suporte para rotas internacionais.

7. **Predição pontual**: O modelo retorna uma estimativa pontual com
   intervalo de confiança baseado no resíduo do teste, não uma distribuição
   de probabilidade completa.

## Próximos Passos

- [ ] Adicionar mais fontes de dados (preço de combustível, feriados,
      eventos sazonais)
- [ ] Implementar features de temporalidade (dia da semana, semana do ano)
- [ ] Experimentar modelos mais avançados (LightGBM, redes neurais)
- [ ] Adicionar cache de predições para rotas frequentes
- [ ] CI/CD com GitHub Actions (lint, testes, build Docker)
- [ ] Deploy em nuvem (Render, Railway, ou AWS ECS)
- [ ] Monitoramento de deriva de dados (data drift) e desempenho (model
      decay)
- [ ] Interface multilíngue (inglês + português)
- [ ] Autenticação na API (API key ou JWT)

## Contexto Acadêmico

Projeto de Trabalho de Conclusão de Curso (TCC) em Ciência da Computação,
demonstrando o ciclo completo de design de um sistema de ML — da ingestão
de dados e treinamento de modelos à implantação de API e interface de
usuário, com containerização Docker.

**Fonte dos dados**: U.S. Department of Transportation — Bureau of
Transportation Statistics (BTS) DB1B Market data.

## Licença

Projeto acadêmico — TCC Ciência da Computação.
