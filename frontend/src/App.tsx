import { Route, Routes } from "react-router-dom";
import { Layout } from "./components/Layout";
import { Monitoring } from "./pages/Monitoring";
import { ModelLifecycle } from "./pages/ModelLifecycle";
import { StreamSimulator } from "./pages/StreamSimulator";
import { TransactionTester } from "./pages/TransactionTester";

export default function App() {
  return (
    <Routes>
      <Route element={<Layout />}>
        <Route path="/" element={<TransactionTester />} />
        <Route path="/stream" element={<StreamSimulator />} />
        <Route path="/monitoring" element={<Monitoring />} />
        <Route path="/models" element={<ModelLifecycle />} />
      </Route>
    </Routes>
  );
}
