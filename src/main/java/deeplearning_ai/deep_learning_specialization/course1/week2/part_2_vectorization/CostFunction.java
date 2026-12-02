package deeplearning_ai.deep_learning_specialization.course1.week2.part_2_vectorization;

import org.nd4j.linalg.api.ndarray.INDArray;

public interface CostFunction {

    /**
     * 
     * @param logisticRegression Applies vectorization with Nd4J
     * @param datasetFeatureMatrix Should be <b>m x n</b> dimension. (m = dataset sample size, n = feature count)
     * @param targets (real_targets) a <b>IR^m vector</b>
     * @return dL/dz <b>IR^m vector</b>
     */
    INDArray dL_dz(
        LogisticRegression logisticRegression,
        INDArray datasetFeatureMatrix,
        INDArray targets
    );

    INDArray dJ_dw_vector(
        LogisticRegression logisticRegression,
        INDArray datasetFeatureMatrix,
        INDArray targets
    );

    double dJ_db(
        LogisticRegression logisticRegression,
        INDArray datasetFeatureMatrix,
        INDArray targets
    );

    double calculateCost(
        LogisticRegression logisticRegression,
        INDArray datasetFeatureMatrix,
        INDArray targets
    );
}
