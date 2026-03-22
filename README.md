
# Detecção de mudas de eucalipto em imagens TIFF georreferenciadas

## Objetivo

Implementar uma solução para identificar automaticamente mudas de eucalipto a partir de imagens RGB georreferenciadas (formato TIFF), gerando:

- um arquivo GeoJSON com a localização das mudas detectadas
- um arquivo JSON com estatísticas do plantio
- uma métrica simples de homogeneidade


## Abordagem

Como o desafio não fornece dados anotados, optei por uma abordagem não supervisionada baseada em processamento de imagem e análise espacial.

A ideia geral foi transformar a imagem em um mapa contínuo de "probabilidade de vegetação" e, a partir disso, detectar os centros das mudas.

O pipeline segue as etapas abaixo:

1. Leitura do raster  
   Uso de rasterio para ler o TIFF e obter informações de georreferenciamento.

2. Pré-processamento  
   - Normalização dos canais RGB usando percentis  
   - Equalização do canal de brilho para reduzir impacto de variações de iluminação  

3. Cálculo de score de vegetação  
   Combinação de índices derivados do RGB:  
   - ExG (Excess Green)  
   - VARI  
   - Saturação e brilho  

   Isso gera um mapa onde regiões com maior probabilidade de vegetação têm valores mais altos.

4. Correção de sombra  
   Aplicação de uma penalização leve em regiões muito escuras para reduzir falsos positivos.

5. Máscara do raster  
   Uso da máscara nativa do TIFF (dataset_mask) para considerar apenas pixels válidos.

6. Detecção das mudas  
   - Suavização do mapa de score com filtro gaussiano  
   - Uso de máximos locais (peak_local_max) para identificar centros de plantas  

7. Filtro de borda  
   Remoção de detecções muito próximas das bordas da imagem, onde há mais ruído.

8. Georreferenciamento  
   Conversão das coordenadas de pixel para coordenadas reais utilizando o transform do raster.

9. Estatísticas  
   Cálculo de:  
   - total de plantas  
   - área analisada em hectares  
   - plantas por hectare  
   - distância média ao vizinho mais próximo  
   - índice simples de homogeneidade baseado na variação do espaçamento entre plantas (coeficiente de variação da distância ao vizinho mais próximo)  


## Entrada

- Imagem TIFF RGB georreferenciada


## Saídas

Para cada arquivo de entrada são gerados:

- *_detections_points.geojson  
  Pontos georreferenciados representando as mudas detectadas  

- *_stats.json  
  Estatísticas do plantio  

Opcionalmente (modo debug):

- imagens intermediárias (normalização, score, etc.)  
- overlay com as detecções  
- recortes das regiões detectadas  


## Como executar

### Instalar dependências

```bash
pip install -r requirements.txt
```
Executar
```
python main.py --input data/sample.tif --output_dir outputs
```

### Parâmetros principais
- min_dist_m: distância mínima entre mudas (em metros)
- thr_rel: limiar relativo para detecção de picos
- thr_abs: limiar absoluto no mapa de score
- shadow_weight: intensidade da penalização de sombra
- margem_borda_px: margem para remoção de pontos próximos da borda

### Validação

- A validação foi feita principalmente por inspeção visual:
  - comparação entre imagem original e pontos detectados (overlay)
  - análise dos recortes das detecções
  - verificação de consistência espacial (ex: alinhamento em linhas de plantio)

### Limitações
- A utilização apenas de RGB limita a separação entre vegetação e sombra, principalmente em regiões com baixa iluminação
- O método depende de ajuste de parâmetros (thresholds e distância mínima), podendo variar conforme o mosaico e a resolução espacial
- A detecção é baseada em centros de plantas, não em segmentação completa das copas
- Não há validação quantitativa com dados anotados (ground truth), apenas validação visual
- O índice de homogeneidade considera apenas o espaçamento entre plantas e não o tamanho das copas

Essas limitações são esperadas considerando a ausência de dados anotados e o uso exclusivo de imagens RGB.

### Possíveis melhorias
- Uso de imagens multiespectrais (ex: banda NIR)
- Uso de dados anotados para treinamento supervisionado
- Explorar explicitamente o padrão em linhas do plantio
- Segmentação das copas em vez de apenas detecção de centros
- Métricas de homogeneidade mais completas

### Observações
- A solução foi pensada para ser simples, explicável e funcional dentro do tempo do desafio, priorizando:
  - independência de dados anotados
  - facilidade de execução
  - compatibilidade com dados georreferenciados

É um baseline que pode ser evoluído com mais dados e tempo.
