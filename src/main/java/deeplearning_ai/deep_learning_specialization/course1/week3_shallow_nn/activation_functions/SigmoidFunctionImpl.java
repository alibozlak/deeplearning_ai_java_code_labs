package deeplearning_ai.deep_learning_specialization.course1.week3_shallow_nn.activation_functions;

import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.ops.transforms.Transforms;

public class SigmoidFunctionImpl implements SigmoidFunction {

    private static SigmoidFunction sigmoidFunction;

    private SigmoidFunctionImpl(){}

    public static SigmoidFunction create(){
        if (sigmoidFunction == null)
            sigmoidFunction = new SigmoidFunctionImpl();
        return sigmoidFunction;
    }

    @Override
    public INDArray apply(INDArray zMatrix) {
        INDArray minusZMatrix = zMatrix.mul(-1);
        Transforms.exp(minusZMatrix, false);
        minusZMatrix.addi(1).rdivi(1);

        return minusZMatrix;
    }

    @Override
    public INDArray dLayerOutput_dz(INDArray zMatrix) {
        INDArray expZMatrix = Transforms.exp(zMatrix, true);
        INDArray uMatrix = expZMatrix.add(1);

        Transforms.pow(uMatrix, 2, false);
        return expZMatrix.divi(uMatrix);
    }

    @Override
    public String getName() {
        return "Sigmoid";
    }
}
