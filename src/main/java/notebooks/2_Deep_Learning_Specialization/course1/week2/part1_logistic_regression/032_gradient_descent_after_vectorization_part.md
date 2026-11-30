### I will code Gradient Descent after Vectorization Part. 

#### Same logic with previous notebooks. 

$$ 
new\ w_j =\ w_j -\ learningRate\cdot \frac{dJ(\vec{w},b)}{dw_j} 
$$ 

$$ 
new\ b   =\ b   -\ learningRate\cdot \frac{dJ(\vec{w},b)}{db} 
$$ 
<br><br>

```java
int n = featureSize = weightCount;

for (int t = 0; t < trainingStepCount; t++){
    double[] allNew_dJ_dParameter = getAll_dJ_dParameter(logisticRegressionModel, featureMatrix, targets);


    Double[] newWeights = new Double[n];
    Double newBias = logisticRegressionModel.getLinearRegressionPart().getBias() - learningRate * allNew_dJ_dParameter[n];
    for (int j = 0; j < n; j++){
        Double previous_wj = logisticRegressionModel.getLinearRegressionPart().getWeights()[j];
        newWeights[j] = previous_wj -  learningRate * allNew_dJ_dParameter[j];
    }

    logisticRegressionModel.getLinearRegressionPart().updateWeights(newWeights);
    logisticRegressionModel.getLinearRegressionPart().updateBias(newBias);
}

```