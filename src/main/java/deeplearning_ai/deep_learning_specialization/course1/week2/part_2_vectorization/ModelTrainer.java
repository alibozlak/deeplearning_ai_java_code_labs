package deeplearning_ai.deep_learning_specialization.course1.week2.part_2_vectorization;

import org.nd4j.linalg.api.ndarray.INDArray;

public class ModelTrainer {
    
    public static void trainModel(
        LogisticRegression logisticRegression, 
        CostFunction costFunction,
        INDArray datasetFeatureMatrix, 
        INDArray datasetTargets,
        int loopCount, 
        double learningRate
    ) {
        for (int loopIndex = 0; loopIndex < loopCount; loopIndex++){
            INDArray dJdwVector = costFunction.dJ_dw_vector(logisticRegression, datasetFeatureMatrix, datasetTargets);
            dJdwVector.muli(-learningRate);
            INDArray previousWeights = logisticRegression.getLinearRegressionPart().getWeights();
            dJdwVector.addi(previousWeights);

            double previousBias = logisticRegression.getLinearRegressionPart().getBias();
            double dJdb = costFunction.dJ_db(logisticRegression, datasetFeatureMatrix, datasetTargets);
            double newBias = previousBias - learningRate * dJdb;

            logisticRegression.getLinearRegressionPart().updateWeights(dJdwVector);
            logisticRegression.getLinearRegressionPart().updateBias(newBias);

            if (loopIndex % 500 == 0)
                System.out.printf("J = %f  (%d . training step)\n", 
                    costFunction.calculateCost(logisticRegression, datasetFeatureMatrix, datasetTargets),
                    loopIndex + 1
                );
        }
    }
}
