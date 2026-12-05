package deeplearning_ai.deep_learning_specialization.course1.week3_shallow_nn.activation_functions;

import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.ops.transforms.Transforms;

public class ReLUFunctionImpl implements ReLUFunction {

    private static final ReLUFunction INSTANCE = new ReLUFunctionImpl();

    private ReLUFunctionImpl(){}

    public static ReLUFunction getInstance(){
        return INSTANCE;
    }

    @Override
    public INDArray dLayerOutput_dz(INDArray zMatrix) {
        return zMatrix.gte(0.0f).castTo(zMatrix.dataType());
    }

    @Override
    public String getName() {
        return "ReLU";
    }

    @Override
    public INDArray apply(INDArray zMatrix) {
        return Transforms.max(zMatrix, 0.0, true);
    }
    
}
