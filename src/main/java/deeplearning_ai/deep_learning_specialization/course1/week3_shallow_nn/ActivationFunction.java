package deeplearning_ai.deep_learning_specialization.course1.week3_shallow_nn;

import java.util.function.Function;

import org.nd4j.linalg.api.ndarray.INDArray;

public interface ActivationFunction extends Function<INDArray, INDArray> {

    /**
     * @param zMatrix should be <b>(Layer's_Neuron_Count x Sample_count) dimension matrix</b>
     * @return Has been returns <b>(Layer's_Neuron_Count x Sample_count) dimension matrix</b>
     */
    INDArray dLayerOutput_dz(INDArray zMatrix);

    String getName();
}
