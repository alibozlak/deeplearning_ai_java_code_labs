package deeplearning_ai.deep_learning_specialization.course1.week3_shallow_nn.cost_calculators;

import org.nd4j.linalg.api.ndarray.INDArray;

public interface DJ_Dz_Derivativable {

    float dJ_dz(INDArray nnPredictionMatrix, INDArray targetMatrix);
}