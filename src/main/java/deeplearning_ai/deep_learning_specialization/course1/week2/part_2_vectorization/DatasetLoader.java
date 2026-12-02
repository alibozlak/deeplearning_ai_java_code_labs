package deeplearning_ai.deep_learning_specialization.course1.week2.part_2_vectorization;

import java.io.InputStream;
import java.io.InputStreamReader;
import java.nio.charset.StandardCharsets;
import java.util.List;

import org.nd4j.linalg.dataset.DataSet;
import org.nd4j.linalg.factory.Nd4j;

import com.opencsv.CSVReader;

public class DatasetLoader {

    /**
     * @param csvFilePath <b>root path is src/main/resources</b> for maven.
     * @return
     */
    public static DataSet loadDatasetFromCsvFile(String csvFilePath) {
        try (
                InputStream inputStream = DatasetLoader.class.getClassLoader().getResourceAsStream(csvFilePath);
                CSVReader csvReader = new CSVReader(new InputStreamReader(inputStream, StandardCharsets.UTF_8));
            ) {
            if (inputStream == null)
                throw new RuntimeException(String.format("%s file not found!!", csvFilePath));

            List<String[]> rows = csvReader.readAll();

            int sampleCount = rows.size() - 1;
            int featureCount = rows.get(0).length - 1; 

            double[][] features = new double[sampleCount][featureCount];
            double[][] labels = new double[sampleCount][1];

            for (int i = 1; i < rows.size(); i++) {
                String[] row = rows.get(i);
                for (int j = 0; j < featureCount; j++) {
                    features[i - 1][j] = Double.parseDouble(row[j].trim());
                }
                labels[i - 1][0] = Double.parseDouble(row[featureCount].trim());
            }

            return new DataSet(Nd4j.create(features), Nd4j.create(labels));
        } catch (Exception e) {
            throw new RuntimeException(e.getMessage());
        }
    }
}
