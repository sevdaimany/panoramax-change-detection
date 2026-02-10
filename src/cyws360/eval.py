import numpy as np
from collections import defaultdict
from typing import List, Dict, Tuple, Optional, Union, Any
import matplotlib.pyplot as plt
import yaml
from easydict import EasyDict
import os


class BoundingBox:
    """Classe pour représenter une bounding box"""

    def __init__(self, x1: float, y1: float, x2: float, y2: float,
                 class_id: Union[int, str] = 0, confidence: float = 1.0,
                 image_id: Optional[str] = None):
        self.x1 = x1
        self.y1 = y1
        self.x2 = x2
        self.y2 = y2
        self.class_id = class_id
        self.confidence = confidence
        self.image_id = image_id

    def area(self) -> float:
        """Calcule l'aire de la bounding box"""
        return max(0, self.x2 - self.x1) * max(0, self.y2 - self.y1)

    def __repr__(self):
        return f"BBox({self.x1:.1f}, {self.y1:.1f}, {self.x2:.1f}, {self.y2:.1f}, {self.class_id}, conf={self.confidence:.3f})"


def calculate_iou(bbox1: BoundingBox, bbox2: BoundingBox) -> float:
    """Calcule l'IoU entre deux bounding boxes"""
    # Coordonnées de l'intersection
    x1 = max(bbox1.x1, bbox2.x1)
    y1 = max(bbox1.y1, bbox2.y1)
    x2 = min(bbox1.x2, bbox2.x2)
    y2 = min(bbox1.y2, bbox2.y2)

    # Aire de l'intersection
    intersection = max(0, x2 - x1) * max(0, y2 - y1)

    # Aires des boxes
    area1 = bbox1.area()
    area2 = bbox2.area()

    # Aire de l'union
    union = area1 + area2 - intersection

    # IoU
    return intersection / union if union > 0 else 0.0


class mAPEvaluator:
    """Classe principale pour l'évaluation mAP"""

    def __init__(self, iou_thresholds: List[float] = [0.5], class_names: List[str] = None):
        """
        Args:
            iou_thresholds: Liste des seuils IoU à utiliser (ex: [0.5] pour mAP@0.5)
            class_names: Noms des classes (optionnel)
        """
        self.iou_thresholds = iou_thresholds
        self.class_names = class_names or ["object"]
        self.predictions = []
        self.ground_truths = []

    def add_predictions_from_array(self, pred_array: np.ndarray, image_id: str, class_id: Union[int, str] = 0):
        """
        Ajoute des prédictions depuis un array numpy [N, 5] (x1, y1, x2, y2, score)
        Compatible avec votre format extract_single_bbox_result
        """
        if pred_array.size == 0:
            return

        for i in range(pred_array.shape[0]):
            bbox = BoundingBox(
                x1=float(pred_array[i, 0]),
                y1=float(pred_array[i, 1]),
                x2=float(pred_array[i, 2]),
                y2=float(pred_array[i, 3]),
                confidence=float(pred_array[i, 4]),
                class_id=class_id,
                image_id=image_id
            )
            self.predictions.append(bbox)

    def add_ground_truth_from_array(self, gt_array: np.ndarray, image_id: str, class_id: Union[int, str] = 0):
        """
        Ajoute des ground truth depuis un array numpy [N, 4] (x1, y1, x2, y2)
        """
        if gt_array.size == 0:
            return

        for i in range(gt_array.shape[0]):
            bbox = BoundingBox(
                x1=float(gt_array[i, 0]),
                y1=float(gt_array[i, 1]),
                x2=float(gt_array[i, 2]),
                y2=float(gt_array[i, 3]),
                confidence=1.0,  # GT a toujours confiance = 1
                class_id=class_id,
                image_id=image_id
            )
            self.ground_truths.append(bbox)

    def load_ground_truth_from_yaml(self, yaml_path: str):
        """
        Charge les annotations ground truth depuis un fichier YAML
        Format attendu:
        image_id:
          bboxes:
            - [x1, y1, x2, y2, class_id]
            - [x1, y1, x2, y2, class_id]
        """
        with open(yaml_path, 'r') as f:
            gt_data = yaml.safe_load(f)

        for image_id, data in gt_data.items():
            if 'bboxes' in data:
                for bbox_data in data['bboxes']:
                    if len(bbox_data) >= 4:
                        class_id = bbox_data[4] if len(bbox_data) > 4 else 0
                        bbox = BoundingBox(
                            x1=float(bbox_data[0]),
                            y1=float(bbox_data[1]),
                            x2=float(bbox_data[2]),
                            y2=float(bbox_data[3]),
                            class_id=class_id,
                            confidence=1.0,
                            image_id=str(image_id)
                        )
                        self.ground_truths.append(bbox)

    def load_ground_truth_from_txt(self, annotations_dir: str):
        """
        Charge les annotations depuis des fichiers TXT (format YOLO)
        Un fichier par image: image_name.txt
        Format: class_id center_x center_y width height (normalisé 0-1)
        """
        for txt_file in os.listdir(annotations_dir):
            if not txt_file.endswith('.txt'):
                continue

            image_id = txt_file.replace('.txt', '')
            file_path = os.path.join(annotations_dir, txt_file)

            with open(file_path, 'r') as f:
                lines = f.readlines()

            for line in lines:
                parts = line.strip().split()
                if len(parts) >= 5:
                    class_id = int(parts[0])
                    center_x = float(parts[1])
                    center_y = float(parts[2])
                    width = float(parts[3])
                    height = float(parts[4])

                    # Conversion en coordonnées absolues (vous devrez fournir la taille d'image)
                    # Pour l'instant, on garde les coordonnées normalisées
                    x1 = center_x - width / 2
                    y1 = center_y - height / 2
                    x2 = center_x + width / 2
                    y2 = center_y + height / 2

                    bbox = BoundingBox(x1, y1, x2, y2, class_id, 1.0, image_id)
                    self.ground_truths.append(bbox)

    def load_ground_truth_from_bbox_txt(self, annotations_dir: str, class_id: Union[int, str] = 0):
        """
        Charge les annotations depuis des fichiers TXT au format bounding box absolu
        Un fichier par image: image_name.txt
        Format: x1 y1 x2 y2 (une bbox par ligne)
        Compatible avec vos annotations générées par find_bounding_boxes_from_mask
        """
        for txt_file in os.listdir(annotations_dir):
            if not txt_file.endswith('.txt'):
                continue

            image_id = txt_file.replace('.txt', '')
            file_path = os.path.join(annotations_dir, txt_file)

            try:
                with open(file_path, 'r') as f:
                    lines = f.readlines()

                for line in lines:
                    line = line.strip()
                    if not line:  # Ignorer les lignes vides
                        continue

                    parts = line.split()
                    if len(parts) >= 4:
                        x1 = float(parts[0])
                        y1 = float(parts[1])
                        x2 = float(parts[2])
                        y2 = float(parts[3])

                        bbox = BoundingBox(x1, y1, x2, y2, class_id, 1.0, image_id)
                        self.ground_truths.append(bbox)

            except Exception as e:
                print(f"Erreur lors de la lecture de {file_path}: {e}")
                continue

    def load_ground_truth_from_structure(self, annotations_base_dir: str, task_nums: List[int] = None,
                                         directions: List[str] = None, class_id: Union[int, str] = 0):
        """
        Charge les annotations depuis votre structure de dossiers spécifique:
        annotations_base_dir/task X/direction/fichier.txt

        Args:
            annotations_base_dir: Dossier racine des annotations (ex: "annotations")
            task_nums: Liste des numéros de tâches à charger (ex: [4, 5, 6])
            directions: Liste des directions à charger (ex: ["avant", "arriere"])
            class_id: ID de classe à assigner à toutes les annotations
        """
        if task_nums is None:
            task_nums = list(range(4, 13))  # Par défaut, tasks 4 à 12

        if directions is None:
            directions = ['avant', 'arriere', 'gauche', 'droite']

        total_loaded = 0

        for task_num in task_nums:
            task_folder = os.path.join(annotations_base_dir, f"task {task_num}")

            if not os.path.exists(task_folder):
                print(f"Dossier {task_folder} introuvable, passage au suivant...")
                continue

            for direction in directions:
                direction_folder = os.path.join(task_folder, direction)

                if not os.path.exists(direction_folder):
                    continue

                # Charger toutes les annotations de ce dossier
                initial_count = len(self.ground_truths)

                for txt_file in os.listdir(direction_folder):
                    if not txt_file.endswith('.txt'):
                        continue

                    # Créer un ID d'image unique incluant task et direction
                    base_name = txt_file.replace('.txt', '')
                    image_id = f"task{task_num}_{direction}_{base_name}"
                    file_path = os.path.join(direction_folder, txt_file)

                    try:
                        with open(file_path, 'r') as f:
                            lines = f.readlines()

                        for line in lines:
                            line = line.strip()
                            if not line:
                                continue

                            parts = line.split()
                            if len(parts) >= 4:
                                x1 = float(parts[0])
                                y1 = float(parts[1])
                                x2 = float(parts[2])
                                y2 = float(parts[3])

                                bbox = BoundingBox(x1, y1, x2, y2, class_id, 1.0, image_id)
                                self.ground_truths.append(bbox)

                    except Exception as e:
                        print(f"Erreur lors de la lecture de {file_path}: {e}")
                        continue

                loaded_in_direction = len(self.ground_truths) - initial_count
                if loaded_in_direction > 0:
                    print(f"Chargé {loaded_in_direction} annotations GT pour task {task_num} - {direction}")
                    total_loaded += loaded_in_direction

        print(f"Total annotations GT chargées: {total_loaded}")
        return total_loaded

    def calculate_ap_for_class(self, class_id: Union[int, str], iou_threshold: float) -> Tuple[
        float, np.ndarray, np.ndarray]:
        """Calcule l'Average Precision pour une classe donnée à un seuil IoU"""

        # Filtrer les prédictions et GT pour cette classe
        class_predictions = [p for p in self.predictions if p.class_id == class_id]
        class_gt = [gt for gt in self.ground_truths if gt.class_id == class_id]

        if not class_predictions or not class_gt:
            return 0.0, np.array([]), np.array([])

        # Trier les prédictions par confiance décroissante
        class_predictions.sort(key=lambda x: x.confidence, reverse=True)

        # Initialiser les arrays pour TP, FP
        num_predictions = len(class_predictions)
        tp = np.zeros(num_predictions)
        fp = np.zeros(num_predictions)

        # Grouper les GT par image
        gt_by_image = defaultdict(list)
        for gt in class_gt:
            gt_by_image[gt.image_id].append(gt)

        # Tracker les GT déjà matchées
        gt_matched = defaultdict(lambda: defaultdict(bool))

        # Pour chaque prédiction
        for i, pred in enumerate(class_predictions):
            image_gts = gt_by_image.get(pred.image_id, [])

            best_iou = 0.0
            best_gt_idx = -1

            # Trouver la meilleure GT correspondante
            for j, gt in enumerate(image_gts):
                iou = calculate_iou(pred, gt)
                if iou > best_iou:
                    best_iou = iou
                    best_gt_idx = j

            # Déterminer si c'est TP ou FP
            """ if best_iou >= iou_threshold and best_gt_idx != -1:
                if not gt_matched[pred.image_id][best_gt_idx]:
                    tp[i] = 1
                    gt_matched[pred.image_id][best_gt_idx] = True
                else:
                    fp[i] = 1  # GT déjà matchée
            else:
                fp[i] = 1 """
            if best_iou >= iou_threshold and best_gt_idx != -1:
                tp[i] = 1
            else:
                fp[i] = 1

        # Calculer précision et rappel cumulés
        tp_cumsum = np.cumsum(tp)
        fp_cumsum = np.cumsum(fp)

        total_gt = len(class_gt)
        recalls = tp_cumsum / total_gt if total_gt > 0 else np.zeros_like(tp_cumsum)
        precisions = tp_cumsum / (tp_cumsum + fp_cumsum)

        # Calculer l'AP (méthode d'interpolation)
        ap = self._calculate_ap_from_pr_curve(precisions, recalls)

        return ap, precisions, recalls

    def _calculate_ap_from_pr_curve(self, precisions: np.ndarray, recalls: np.ndarray) -> float:
        """Calcule l'AP depuis une courbe précision-rappel (méthode 11-points ou all-points)"""
        # Ajouter des points aux extrémités
        mrec = np.concatenate(([0.0], recalls, [1.0]))
        mpre = np.concatenate(([0.0], precisions, [0.0]))

        # Interpolation vers l'arrière
        for i in range(mpre.size - 1, 0, -1):
            mpre[i - 1] = np.maximum(mpre[i - 1], mpre[i])

        # Calculer l'aire sous la courbe
        i = np.where(mrec[1:] != mrec[:-1])[0]
        ap = np.sum((mrec[i + 1] - mrec[i]) * mpre[i + 1])

        return ap

    def evaluate(self) -> Dict[str, Any]:
        """Évalue et retourne les métriques mAP"""
        results = {}

        # Obtenir toutes les classes uniques
        all_classes = set()
        for p in self.predictions:
            all_classes.add(p.class_id)
        for gt in self.ground_truths:
            all_classes.add(gt.class_id)

        all_classes = sorted(list(all_classes))

        for iou_thresh in self.iou_thresholds:
            results[f'mAP@{iou_thresh}'] = {}
            aps = []

            for class_id in all_classes:
                ap, precisions, recalls = self.calculate_ap_for_class(class_id, iou_thresh)
                class_name = self.class_names[class_id] if class_id < len(self.class_names) else f"class_{class_id}"

                results[f'mAP@{iou_thresh}'][class_name] = {
                    'AP': ap,
                    'precision_curve': precisions,
                    'recall_curve': recalls
                }
                aps.append(ap)

            # Calculer le mAP moyen
            results[f'mAP@{iou_thresh}']['mean'] = np.mean(aps) if aps else 0.0

        return results

    def print_results(self, results: Dict[str, Any]):
        """Affiche les résultats de façon lisible"""
        print("\n" + "=" * 50)
        print("RÉSULTATS D'EVALUATION mAP")
        print("=" * 50)

        for iou_key, iou_results in results.items():
            print(f"\n{iou_key}:")
            print("-" * 30)

            for class_name, metrics in iou_results.items():
                if class_name == 'mean':
                    print(f"mAP moyen: {metrics:.4f}")
                else:
                    print(f"{class_name}: AP = {metrics['AP']:.4f}")

    def plot_pr_curves(self, results: Dict[str, Any], save_path: str = None):
        """Plot les courbes précision-rappel"""
        fig, axes = plt.subplots(1, len(self.iou_thresholds), figsize=(6 * len(self.iou_thresholds), 5))
        if len(self.iou_thresholds) == 1:
            axes = [axes]

        for i, (iou_key, iou_results) in enumerate(results.items()):
            ax = axes[i]

            for class_name, metrics in iou_results.items():
                if class_name != 'mean' and 'precision_curve' in metrics:
                    ax.plot(metrics['recall_curve'], metrics['precision_curve'],
                            label=f"{class_name} (AP={metrics['AP']:.3f})")

            ax.set_xlabel('Recall')
            ax.set_ylabel('Precision')
            ax.set_title(f'Courbes P-R {iou_key}')
            ax.legend()
            ax.grid(True)

        plt.tight_layout()
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.show()

    def clear(self):
        """Reset les données"""
        self.predictions.clear()
        self.ground_truths.clear()


# Fonction d'intégration avec votre pipeline existant (version générique)
def evaluate_model_predictions(pred_arrays: List[np.ndarray],
                               gt_arrays: List[np.ndarray],
                               image_ids: List[str],
                               iou_thresholds: List[float] = [0.5],
                               class_names: List[str] = None) -> Tuple[Dict[str, Any], 'mAPEvaluator']:
    """
    Fonction générique pour évaluer vos prédictions (si vous avez déjà les GT en arrays)

    Args:
        pred_arrays: Liste d'arrays numpy [N, 5] (vos résultats extract_single_bbox_result)
        gt_arrays: Liste d'arrays numpy [N, 4] ou [N, 5] (ground truth)
        image_ids: Liste des IDs d'images correspondants
        iou_thresholds: Seuils IoU à évaluer
        class_names: Noms des classes

    Returns:
        Tuple (résultats, evaluator)
    """
    evaluator = mAPEvaluator(iou_thresholds, class_names)

    # Ajouter toutes les prédictions et GT
    for pred_array, gt_array, image_id in zip(pred_arrays, gt_arrays, image_ids):
        evaluator.add_predictions_from_array(pred_array, image_id)
        evaluator.add_ground_truth_from_array(gt_array, image_id)

    # Évaluer
    results = evaluator.evaluate()
    evaluator.print_results(results)

    return results, evaluator


# Fonction d'intégration spécifique à votre pipeline
def evaluate_with_ground_truth_annotations(pred_arrays: List[np.ndarray],
                                           image_ids: List[str],
                                           annotations_base_dir: str = "annotations",
                                           task_nums: List[int] = None,
                                           directions: List[str] = None,
                                           iou_thresholds: List[float] = [0.5],
                                           class_names: List[str] = None) -> Tuple[Dict[str, Any], 'mAPEvaluator']:
    """
    Fonction spécialisée pour évaluer vos prédictions avec vos annotations ground truth

    Args:
        pred_arrays: Liste d'arrays numpy [N, 5] (vos résultats extract_single_bbox_result)
        image_ids: Liste des IDs d'images correspondants
        annotations_base_dir: Dossier racine de vos annotations ("annotations")
        task_nums: Numéros de tâches à évaluer (ex: [4, 5, 6])
        directions: Directions à évaluer (ex: ["avant", "arriere"])
        iou_thresholds: Seuils IoU à évaluer
        class_names: Noms des classes

    Returns:
        Tuple (résultats, evaluator)
    """
    evaluator = mAPEvaluator(iou_thresholds, class_names)

    # Charger toutes les annotations ground truth depuis votre structure
    gt_count = evaluator.load_ground_truth_from_structure(
        annotations_base_dir, task_nums, directions
    )

    if gt_count == 0:
        print("❌ Aucune annotation ground truth chargée ! Vérifiez vos chemins.")
        return {}, evaluator

    # Ajouter toutes les prédictions
    for pred_array, image_id in zip(pred_arrays, image_ids):
        evaluator.add_predictions_from_array(pred_array, image_id)

    print(f"📊 Évaluation avec {len(evaluator.predictions)} prédictions et {len(evaluator.ground_truths)} GT")

    # Évaluer
    results = evaluator.evaluate()
    evaluator.print_results(results)

    return results, evaluator


def create_evaluation_mapping(batch_metadata_path: str, annotations_base_dir: str) -> Dict[str, str]:
    """
    Crée un mapping entre vos images de batch et vos annotations ground truth

    Args:
        batch_metadata_path: Chemin vers votre fichier metadata YAML
        annotations_base_dir: Dossier de base des annotations

    Returns:
        Dictionnaire mapping batch_image_id -> annotation_file_path
    """
    # Charger le metadata du batch
    with open(batch_metadata_path, 'r') as f:
        batch_data = yaml.safe_load(f)

    mapping = {}

    # Analyser la structure de votre batch metadata pour créer le mapping
    # Cette fonction devra être adaptée selon votre format exact de metadata

    return mapping


# Intégration complète dans votre pipeline principal
def integrate_evaluation_in_main_pipeline():
    """
    Exemple d'intégration complète dans votre fonction main()
    """
    return """
# Dans votre fonction main(), après le traitement des prédictions:

def main(...):
    # Votre code existant...

    # Stockage pour l'évaluation
    all_predictions_img1 = []
    all_predictions_img2 = []
    image_ids_img1 = []
    image_ids_img2 = []

    for i, (image1_det_sample, image2_det_sample) in enumerate(zip(batch_image1_predicted_bboxes, batch_image2_predicted_bboxes)):
        # Votre traitement existant...
        image1_bboxes = extract_single_bbox_result(image1_det_sample)
        image2_bboxes = extract_single_bbox_result(image2_det_sample)

        # Votre filtrage existant...
        image1_bboxes = remove_bboxes_with_area_less_than(image1_bboxes, filter_predictions_with_area_under)
        image2_bboxes = remove_bboxes_with_area_less_than(image2_bboxes, filter_predictions_with_area_under)

        image1_bboxes, scores1 = suppress_overlapping_bboxes(image1_bboxes[:, :4], image1_bboxes[:, 4])
        image2_bboxes, scores2 = suppress_overlapping_bboxes(image2_bboxes[:, :4], image2_bboxes[:, 4])

        # Reconstruire le format [N, 5] après NMS
        if len(image1_bboxes) > 0:
            image1_final = np.column_stack([image1_bboxes, scores1])
        else:
            image1_final = np.empty((0, 5))

        if len(image2_bboxes) > 0:
            image2_final = np.column_stack([image2_bboxes, scores2])
        else:
            image2_final = np.empty((0, 5))

        # Stocker pour évaluation avec IDs qui matchent vos annotations
        # IMPORTANT: Les image_ids doivent correspondre à vos noms de fichiers d'annotations
        # Exemple: si votre annotation est "annotations/task 4/avant/image_001.txt"
        # alors l'image_id doit être "task4_avant_image_001"

        image_ids_img1.append(f"task4_avant_image_{i:03d}")  # Adapter selon votre naming
        image_ids_img2.append(f"task4_arriere_image_{i:03d}")  # Adapter selon votre naming

        all_predictions_img1.append(image1_final)
        all_predictions_img2.append(image2_final)

        # Votre visualisation existante...
        visualise_predictions(...)

    # === ÉVALUATION FINALE ===
    print("\\n" + "="*60)
    print("DÉBUT DE L'ÉVALUATION mAP")
    print("="*60)

    # Évaluation pour image1 (ex: direction "avant")
    print("\\n=== ÉVALUATION IMAGE 1 (AVANT) ===")
    results1, evaluator1 = evaluate_with_ground_truth_annotations(
        pred_arrays=all_predictions_img1,
        image_ids=image_ids_img1,
        annotations_base_dir="annotations",
        task_nums=[4, 5, 6],  # Adaptez selon vos tasks
        directions=["avant"],
        iou_thresholds=[0.5, 0.75, 0.9],
        class_names=["object"]
    )

    # Évaluation pour image2 (ex: direction "arriere")
    print("\\n=== ÉVALUATION IMAGE 2 (ARRIERE) ===")
    results2, evaluator2 = evaluate_with_ground_truth_annotations(
        pred_arrays=all_predictions_img2,
        image_ids=image_ids_img2,
        annotations_base_dir="annotations",
        task_nums=[4, 5, 6],
        directions=["arriere"],
        iou_thresholds=[0.5, 0.75, 0.9],
        class_names=["object"]
    )

    # Sauvegarder les courbes P-R
    if results1:
        evaluator1.plot_pr_curves(results1, f"{output_dir}/pr_curves_img1.png")
    if results2:
        evaluator2.plot_pr_curves(results2, f"{output_dir}/pr_curves_img2.png")

    # Résumé final
    print("\\n" + "="*60)
    print("RÉSUMÉ DE L'ÉVALUATION")
    print("="*60)

    if results1:
        map50_img1 = results1.get('mAP@0.5', {}).get('mean', 0)
        print(f"mAP@0.5 Image1: {map50_img1:.4f}")

    if results2:
        map50_img2 = results2.get('mAP@0.5', {}).get('mean', 0)
        print(f"mAP@0.5 Image2: {map50_img2:.4f}")

    print("="*60)
"""


# Exemple d'utilisation avec votre code existant
def integrate_with_your_pipeline():
    """
    Exemple d'intégration dans votre boucle principale
    """
    # Dans votre boucle for existante, ajoutez:

    # Stockage des résultats pour évaluation
    all_predictions = []
    all_ground_truths = []  # Vous devez charger vos annotations GT
    image_ids = []

    # Dans votre boucle for i, (...):
    for i in range(len(batch_image1_predicted_bboxes)):
        # Votre code existant...
        image1_bboxes = extract_single_bbox_result(batch_image1_predicted_bboxes[i])

        # Stocker pour évaluation
        all_predictions.append(image1_bboxes)
        image_ids.append(f"image_{i}")

        # TODO: Charger les annotations GT correspondantes
        # gt_bboxes = load_your_ground_truth(i)  # À implémenter
        # all_ground_truths.append(gt_bboxes)

    # Évaluation finale
    # results, evaluator = evaluate_model_predictions(
    #     all_predictions, all_ground_truths, image_ids,
    #     iou_thresholds=[0.5, 0.75],
    #     class_names=["object"]
    # )

    # evaluator.plot_pr_curves(results, "pr_curves.png")


# Fonctions de test et de vérification
def test_ground_truth_loading(annotations_base_dir: str = "annotations",
                              task_nums: List[int] = [4],
                              directions: List[str] = ["avant"]):
    """
    Teste le chargement des annotations ground truth depuis votre structure
    """
    print("🧪 Test de chargement des annotations ground truth")
    print("=" * 50)

    evaluator = mAPEvaluator([0.5])
    gt_count = evaluator.load_ground_truth_from_structure(
        annotations_base_dir, task_nums, directions
    )

    if gt_count == 0:
        print("❌ Aucune annotation chargée !")
        print("Vérifiez que la structure suivante existe :")
        for task_num in task_nums:
            for direction in directions:
                expected_path = os.path.join(annotations_base_dir, f"task {task_num}", direction)
                print(f"  📁 {expected_path}/")
        return False

    print(f"✅ {gt_count} annotations ground truth chargées avec succès !")

    # Afficher quelques exemples
    print("\n📋 Aperçu des annotations chargées :")
    for i, gt in enumerate(evaluator.ground_truths[:5]):  # Afficher les 5 premières
        print(f"  {i + 1}. {gt}")

    if len(evaluator.ground_truths) > 5:
        print(f"  ... et {len(evaluator.ground_truths) - 5} autres")

    # Statistiques par image
    from collections import Counter
    image_counts = Counter(gt.image_id for gt in evaluator.ground_truths)
    print(f"\n📊 Répartition par image (top 5) :")
    for image_id, count in image_counts.most_common(5):
        print(f"  {image_id}: {count} bbox(es)")

    return True


def quick_evaluation_test():
    """
    Test rapide avec des données factices pour vérifier que l'évaluation fonctionne
    """
    print("🧪 Test d'évaluation rapide avec données factices")
    print("=" * 50)

    # Créer des données de test
    evaluator = mAPEvaluator([0.5, 0.75])

    # Quelques ground truth factices
    evaluator.add_ground_truth_from_array(
        np.array([[10, 10, 50, 50], [100, 100, 150, 150]]),
        "test_image_1"
    )
    evaluator.add_ground_truth_from_array(
        np.array([[20, 20, 60, 60]]),
        "test_image_2"
    )

    # Quelques prédictions factices
    evaluator.add_predictions_from_array(
        np.array([[12, 12, 48, 48, 0.9], [102, 98, 148, 152, 0.8]]),
        "test_image_1"
    )
    evaluator.add_predictions_from_array(
        np.array([[25, 25, 65, 65, 0.7]]),
        "test_image_2"
    )

    # Évaluation
    results = evaluator.evaluate()
    evaluator.print_results(results)

    # Vérifier les résultats
    if results and 'mAP@0.5' in results:
        map50 = results['mAP@0.5']['mean']
        print(f"\n✅ Test réussi ! mAP@0.5 = {map50:.4f}")
        return True
    else:
        print("❌ Échec du test d'évaluation")
        return False


def debug_image_id_matching(pred_image_ids: List[str], annotations_base_dir: str):
    """
    Aide au debug : vérifie la correspondance entre les IDs d'images de prédiction
    et les fichiers d'annotations disponibles
    """
    print("🔍 Debug : correspondance des IDs d'images")
    print("=" * 50)

    # Collecter tous les fichiers d'annotations disponibles
    available_annotations = set()

    for task_num in range(4, 13):
        task_folder = os.path.join(annotations_base_dir, f"task {task_num}")
        if not os.path.exists(task_folder):
            continue

        for direction in ['avant', 'arriere', 'gauche', 'droite']:
            direction_folder = os.path.join(task_folder, direction)
            if not os.path.exists(direction_folder):
                continue

            for txt_file in os.listdir(direction_folder):
                if txt_file.endswith('.txt'):
                    base_name = txt_file.replace('.txt', '')
                    annotation_id = f"task{task_num}_{direction}_{base_name}"
                    available_annotations.add(annotation_id)

    print(f"📁 {len(available_annotations)} fichiers d'annotations trouvés")
    print(f"🔮 {len(pred_image_ids)} IDs de prédictions à matcher")

    # Vérifier les correspondances
    matched = 0
    unmatched_preds = []

    for pred_id in pred_image_ids:
        if pred_id in available_annotations:
            matched += 1
        else:
            unmatched_preds.append(pred_id)

    print(f"\n✅ {matched} correspondances trouvées")
    print(f"❌ {len(unmatched_preds)} prédictions sans annotation correspondante")

    if unmatched_preds:
        print("\n🔍 IDs de prédictions sans correspondance :")
        for pred_id in unmatched_preds[:10]:  # Afficher les 10 premiers
            print(f"  - {pred_id}")
        if len(unmatched_preds) > 10:
            print(f"  ... et {len(unmatched_preds) - 10} autres")

    # Suggestions d'amélioration
    if matched == 0:
        print("\n💡 Suggestions :")
        print("1. Vérifiez le format de vos image_ids")
        print("2. Exemples d'annotations disponibles :")
        for i, ann_id in enumerate(list(available_annotations)[:5]):
            print(f"   - {ann_id}")
        print("3. Vos image_ids doivent suivre le format : taskX_direction_filename")


# Exemple d'utilisation complète
def run_complete_evaluation_example():
    """
    Exemple complet d'évaluation avec vos données
    """
    print("🚀 EXEMPLE COMPLET D'ÉVALUATION")
    print("=" * 60)

    # 1. Tester le chargement des annotations
    print("\n1️⃣ Test de chargement des annotations...")
    if not test_ground_truth_loading("annotations", [4, 5], ["avant", "arriere"]):
        print("❌ Impossible de continuer sans annotations GT")
        return

    # 2. Test d'évaluation rapide
    print("\n2️⃣ Test d'évaluation rapide...")
    if not quick_evaluation_test():
        print("❌ Problème avec l'évaluation")
        return

    # 3. Exemple avec vos données (à adapter)
    print("\n3️⃣ Exemple d'évaluation avec vos données réelles...")
    print("""
    # Dans votre code principal, utilisez :

    results, evaluator = evaluate_with_ground_truth_annotations(
        pred_arrays=all_predictions_img1,
        image_ids=image_ids_img1,
        annotations_base_dir="annotations",
        task_nums=[4, 5, 6],
        directions=["avant"],
        iou_thresholds=[0.5, 0.75, 0.9],
        class_names=["object"]
    )
    """)

    print("✅ Prêt pour l'évaluation !")


if __name__ == "__main__":
    # Tests et exemples
    run_complete_evaluation_example()