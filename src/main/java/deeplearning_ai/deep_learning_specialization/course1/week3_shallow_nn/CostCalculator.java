package deeplearning_ai.deep_learning_specialization.course1.week3_shallow_nn;

import org.nd4j.linalg.api.ndarray.INDArray;

public interface CostCalculator {

    float calculateCost(
        ArtificialNeuralNetwork artificialNeuralNetwork,
        INDArray featureMatrix,
        INDArray labelMatrix
    );

    float dJ_dyHat(
        INDArray nnPredictionMatrix,
        INDArray targetMatrix
    );

}
