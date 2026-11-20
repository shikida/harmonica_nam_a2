# harmonica_nam_a2

Ferramentas e modelo NAM A2 treinado para testes com o M-VAVE Pocket AMP.

## Modelo treinado

O arquivo [model.nam](treino_a2/modelos/2026-11-20-14-04-36/model.nam)
contem os submodelos Lite e Full, treinados a 48 kHz. O Lite foi importado
no Pocket AMP; o Full apresentou erro de importacao no dispositivo testado.
Depois de importar o modelo pelo M-EFCS, use **Save to Device**.

## Gerador sintetico experimental

Requer Python 3.10 ou mais recente; o gerador usa somente a biblioteca padrao:

```powershell
python .\generate_synthetic_a2.py
```

O comando cria `harmonica_synthetic_a2.nam`. Para escolher outro caminho:

```powershell
python .\generate_synthetic_a2.py --output .\models\harmonica_synthetic_a2.nam
```

O arquivo sintetico utiliza pesos deterministicos, mas foi rejeitado pelo NAM
Core por falta da chave `weights` no nivel principal. Ele nao e um modelo
validado e nao deve ser confundido com o modelo treinado acima.

## Gerar sinal de entrada para captura

Para criar um estimulo seco de 10 minutos, com notas tipo gaita, variacao de
intensidade e varreduras de frequencia, execute:

```powershell
python .\generate_training_signal.py
```

O comando cria `harmonica_training_input.wav` em 48 kHz, mono e PCM de 16 bits.
Reproduza esse sinal na cadeia de efeitos e grave a saida processada sem mudar
os ajustes. Os arquivos de entrada e saida devem ter exatamente a mesma
duracao e estar alinhados no tempo para treinamento NAM.

Esse WAV e um estimulo sintetico para teste, nao uma gravacao real de gaita.
Para um modelo mais representativo do instrumento, prefira gravar uma
performance limpa de gaita e reamplificar essa mesma gravacao pela cadeia de
efeitos.
