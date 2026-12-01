package deeplearning_ai.machine_learning_specialization.course1.week2.with_nd4j;

import java.util.function.Function;

import org.nd4j.linalg.api.ndarray.INDArray;

public interface MultivariableFunction extends Function<INDArray, Double> {
    
    INDArray getWeights();
    double getBias();

    void updateWeights(INDArray newWeights);
    void updateBias(double newBias);

    /**
     * 
     * @param datasetFeatureMatrix Should be <b>m x n</b> dimension. (m = dataset sample size, n = feature count)
     * @return a <b>IR^m</b> vector 
     */
    INDArray applyAll(INDArray datasetFeatureMatrix);
}
