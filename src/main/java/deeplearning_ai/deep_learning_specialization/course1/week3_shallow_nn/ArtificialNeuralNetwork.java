package deeplearning_ai.deep_learning_specialization.course1.week3_shallow_nn;

import java.util.function.Function;

import org.nd4j.linalg.api.ndarray.INDArray;

public interface ArtificialNeuralNetwork extends Function<INDArray, INDArray> {

    /**
     * 
     * @return <b>Layers' Matrix</b>
     */
    NNLayer[][] getLayers();
}
